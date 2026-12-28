import random
import copy
import numpy as np
import gymnasium as gym
import os
import json
from multiprocessing import Process, Queue

# ================= CONFIGURAÇÕES DO AMBIENTE =================
ENABLE_WIND = True
WIND_POWER = 15.0
TURBULENCE_POWER = 0.0
GRAVITY = -10.0
RENDER_MODE = 'human'
TEST_EPISODES = 500 # Reduzido de 500 para não demorar uma eternidade nos testes de 243 experiências
STEPS = 500

NUM_PROCESSES = os.cpu_count()
evaluationQueue = Queue()
evaluatedQueue = Queue()

# ================= CONFIGURAÇÕES GLOBAIS BASE =================
nInputs = 8
nOutputs = 2
POPULATION_SIZE = 100
NUMBER_OF_GENERATIONS = 100
PROB_CROSSOVER = 0.9
PROB_MUTATION = 0.05
ELITE_SIZE = 1
STD_DEV = 0.1

seeds = [964, 952, 364, 913, 140, 726, 112, 631, 881, 844, 965, 672, 335, 611, 457, 591, 551, 538, 673, 437, 513, 893, 709, 489, 788, 709, 751, 467, 596, 976]

# Valores default caso o worker não consiga ler
SHAPE = (nInputs, 12, nOutputs)
CURRENT_OBJ = 'base'
CURRENT_SEL = 'tour3'
CURRENT_CROSS = 'uniform'
CURRENT_MUT = 'gauss'

# ================= FUNÇÕES CORE (COM LEITURA DE CONFIG) =================

def get_config():
    try:
        with open('worker_config.json', 'r') as f:
            config = json.load(f)
            config['SHAPE'] = tuple(config['SHAPE'])
            return config
    except:
        return {'SHAPE': SHAPE, 'CURRENT_OBJ': CURRENT_OBJ, 'CURRENT_SEL': CURRENT_SEL, 'CURRENT_CROSS': CURRENT_CROSS, 'CURRENT_MUT': CURRENT_MUT}

def network(shape, observation, ind):
    x = observation[:]
    offset = 0
    for i in range(1, len(shape)):
        y = np.zeros(shape[i])
        for j in range(shape[i]):
            for k in range(len(x)):
                y[j] += x[k] * ind[offset + k + j * len(x)]
        offset += len(x) * shape[i]
        x = np.tanh(y)
    return x

def check_successful_landing(observation):
    x = observation[0]
    vy = observation[3]
    theta = observation[4]
    contact_left = observation[6]
    contact_right = observation[7]

    legs_touching = contact_left == 1 and contact_right == 1
    on_landing_pad = abs(x) <= 0.2
    stable_velocity = vy > -0.2
    stable_orientation = abs(theta) < np.deg2rad(20)
    stable = stable_velocity and stable_orientation

    if legs_touching and on_landing_pad and stable:
        return True
    return False

def objective_function(observation_history):
    # Obtém a configuração atual para determinar a função de aptidão a usar
    config = get_config()
    obj_type = config['CURRENT_OBJ']
    
    # Extrai o último e o penúltimo estado para avaliar a aterragem e estabilidade
    last_obs = observation_history[-1]
    prev_obs = observation_history[-2]
    x, y = prev_obs[0], prev_obs[1]
    vx, vy = prev_obs[2], prev_obs[3]
    theta = prev_obs[4]
    
    # Verifica se a aterragem foi bem sucedida
    success = check_successful_landing(last_obs)
    fitness = 0
    
    # Aplica a função de aptidão correspondente à configuração escolhida
    if obj_type == 'base':
        fitness = -abs(x)*10 - abs(y)*10 - abs(vy)*10 - abs(theta)*10
    elif obj_type == 'wind_1':
        fitness = -abs(x)*10 - abs(y)*5 - abs(vx)*10 - abs(vy)*5 - abs(theta)*5
    elif obj_type == 'wind_2':
        fitness = -abs(x)*20 - abs(y)*10 - abs(vx)*20 - abs(vy)*10 - abs(theta)*15
        
    # Recompensa massiva em caso de sucesso
    if success:
        fitness += 100
        
    return fitness, success

def parent_selection(population):
    # Obtém o tipo de seleção configurado
    config = get_config()
    sel_type = config['CURRENT_SEL']
    
    if sel_type == 'tour3':
        # Torneio de 3: escolhe 3 aleatórios e devolve o melhor
        tournament = random.sample(population, 3)
        tournament.sort(key=lambda ind: ind['fitness'], reverse=True)
        return copy.deepcopy(tournament[0])
    elif sel_type == 'tour5':
        # Torneio de 5: escolhe 5 aleatórios e devolve o melhor
        tournament = random.sample(population, 5)
        tournament.sort(key=lambda ind: ind['fitness'], reverse=True)
        return copy.deepcopy(tournament[0])
    elif sel_type == 'roulette':
        # Roleta: seleção baseada na probabilidade proporcional à aptidão
        min_fitness = min(ind['fitness'] for ind in population)
        adjusted_fitnesses = [ind['fitness'] - min_fitness + 1 for ind in population]
        total_fitness = sum(adjusted_fitnesses)
        pick = random.uniform(0, total_fitness)
        current = 0
        for i, ind in enumerate(population):
            current += adjusted_fitnesses[i]
            if current > pick:
                return copy.deepcopy(ind)
        return copy.deepcopy(population[-1])

def crossover(parent1, parent2):
    # Obtém o tipo de cruzamento configurado
    config = get_config()
    cross_type = config['CURRENT_CROSS']
    child_genotype = []
    
    if cross_type == 'uniform':
        # Cruzamento uniforme: 50% de probabilidade de herdar de cada progenitor
        for i in range(len(parent1['genotype'])):
            if random.random() < 0.5:
                child_genotype.append(parent1['genotype'][i])
            else:
                child_genotype.append(parent2['genotype'][i])
                
    elif cross_type == '1point':
        # Cruzamento de 1 ponto: divide os genótipos num ponto aleatório e junta as metades
        point = random.randint(1, len(parent1['genotype']) - 1)
        child_genotype = parent1['genotype'][:point] + parent2['genotype'][point:]
        
    elif cross_type == 'arithmetic':
        # Cruzamento aritmético: combinação linear ponderada de ambos os genes
        for i in range(len(parent1['genotype'])):
            alpha = random.random()
            gene = alpha * parent1['genotype'][i] + (1.0 - alpha) * parent2['genotype'][i]
            child_genotype.append(gene)
            
    return {'genotype': child_genotype, 'fitness': None}

def mutation(ind):
    # Obtém o tipo de mutação configurado
    config = get_config()
    mut_type = config['CURRENT_MUT']
    mutated_genotype = []
    
    for weight in ind['genotype']:
        # Verifica se o gene atual vai sofrer mutação
        if random.random() < PROB_MUTATION:
            if mut_type == 'gauss':
                # Adiciona ruído gaussiano ao peso atual
                new_weight = weight + random.gauss(0, STD_DEV)
            elif mut_type == 'random':
                # Substitui por um novo valor completamente aleatório
                new_weight = random.uniform(-1.0, 1.0)
            elif mut_type == 'sign_flip':
                # Inverte o sinal do peso
                new_weight = -weight
            else:
                new_weight = weight
                
            # Garante que o novo peso se mantém dentro dos limites [-1.0, 1.0]
            new_weight = max(-1.0, min(1.0, new_weight))
            mutated_genotype.append(new_weight)
        else:
            # Mantém o gene original caso não sofra mutação
            mutated_genotype.append(weight)
            
    ind['genotype'] = mutated_genotype
    return ind

def simulate(genotype, render_mode=None, seed=None, env=None):
    config = get_config()
    shape = config['SHAPE']

    env_was_none = env is None
    if env is None:
        env = gym.make("LunarLander-v3", render_mode=render_mode,
                       continuous=True, gravity=GRAVITY,
                       enable_wind=ENABLE_WIND, wind_power=WIND_POWER,
                       turbulence_power=TURBULENCE_POWER)

    observation, info = env.reset(seed=seed)
    observation_history = [observation]

    for _ in range(STEPS):
        action = network(shape, observation, genotype)
        observation, reward, terminated, truncated, info = env.step(action)
        observation_history.append(observation)

        if terminated == True or truncated == True:
            break

    if env_was_none:
        env.close()

    return objective_function(observation_history)

def evaluate(evaluationQueue, evaluatedQueue):
    env = gym.make("LunarLander-v3", render_mode=None,
                   continuous=True, gravity=GRAVITY,
                   enable_wind=ENABLE_WIND, wind_power=WIND_POWER,
                   turbulence_power=TURBULENCE_POWER)
    while True:
        ind = evaluationQueue.get()

        if ind is None:
            break

        total_fit = 0
        for i in range(3):
            fit, succ = simulate(ind['genotype'], seed=seeds[i], env=env)
            total_fit += fit
        
        ind['fitness'] = total_fit / 3
        evaluatedQueue.put(ind)
        
    env.close()

def evaluate_population(population):
    for i in range(len(population)):
        evaluationQueue.put(population[i])
    new_pop = []
    for i in range(len(population)):
        ind = evaluatedQueue.get()
        new_pop.append(ind)
    return new_pop

def generate_initial_population(genotype_size):
    population = []
    for i in range(POPULATION_SIZE):
        genotype = []
        for j in range(genotype_size):
            genotype += [random.uniform(-1, 1)]
        population.append({'genotype': genotype, 'fitness': None})
    return population

def survival_selection(population, offspring):
    offspring.sort(key=lambda x: x['fitness'], reverse=True)
    p = evaluate_population(population[:ELITE_SIZE])
    new_population = p + offspring[ELITE_SIZE:]
    new_population.sort(key=lambda x: x['fitness'], reverse=True)
    return new_population

def evolution(genotype_size):
    evaluation_processes = []
    for i in range(NUM_PROCESSES):
        evaluation_processes.append(Process(target=evaluate, args=(evaluationQueue, evaluatedQueue)))
        evaluation_processes[-1].start()

    bests = []
    population = list(generate_initial_population(genotype_size))
    population = evaluate_population(population)
    population.sort(key=lambda x: x['fitness'], reverse=True)
    best = (population[0]['genotype']), population[0]['fitness']
    bests.append(best)

    for gen in range(NUMBER_OF_GENERATIONS):
        offspring = []
        while len(offspring) < POPULATION_SIZE:
            if random.random() < PROB_CROSSOVER:
                p1 = parent_selection(population)
                p2 = parent_selection(population)
                ni = crossover(p1, p2)
            else:
                p1 = parent_selection(population)
                ni = copy.deepcopy(p1)

            ni = mutation(ni)
            offspring.append(ni)

        offspring = evaluate_population(offspring)
        population = survival_selection(population, offspring)

        best = (population[0]['genotype']), population[0]['fitness']
        bests.append(best)
        print(f'   Gen {gen}: {best[1]:.2f}')

    for i in range(NUM_PROCESSES):
        evaluationQueue.put(None)
    for p in evaluation_processes:
        p.join()

    return bests

def load_bests(fname):
    bests = []
    with open(fname, 'r') as f:
        for line in f:
            fitness, shape, genotype = line.split('\t')
            bests.append((eval(fitness), eval(shape), eval(genotype)))
    return bests

# ================= MAIN =================
if __name__ == '__main__':
    evolve = False
    render_mode = None
    n_runs = 3
    meta_1 = True

    if meta_1:
        experiments_meta1 = [
            {'id': 1, 'mut': 0.008, 'cross': 0.5, 'elite': 0},
            {'id': 2, 'mut': 0.05,  'cross': 0.5, 'elite': 0},
            {'id': 3, 'mut': 0.008, 'cross': 0.9, 'elite': 0},
            {'id': 4, 'mut': 0.05,  'cross': 0.9, 'elite': 0},
            {'id': 5, 'mut': 0.008, 'cross': 0.5, 'elite': 1},
            {'id': 6, 'mut': 0.05,  'cross': 0.5, 'elite': 1},
            {'id': 7, 'mut': 0.008, 'cross': 0.9, 'elite': 1},
            {'id': 8, 'mut': 0.05,  'cross': 0.9, 'elite': 1}
        ]
        
        SHAPE = (nInputs, 12, nOutputs)
        CURRENT_OBJ = 'base'
        CURRENT_SEL = 'tour3'
        CURRENT_CROSS = 'uniform'
        CURRENT_MUT = 'gauss'
        
        with open('worker_config.json', 'w') as f:
            json.dump({'SHAPE': SHAPE, 'CURRENT_OBJ': CURRENT_OBJ, 'CURRENT_SEL': CURRENT_SEL, 'CURRENT_CROSS': CURRENT_CROSS, 'CURRENT_MUT': CURRENT_MUT}, f)
            
        GENOTYPE_SIZE = 0
        for idx in range(1, len(SHAPE)):
            GENOTYPE_SIZE += SHAPE[idx-1] * SHAPE[idx]

        if evolve:
            print("\n--- A INICIAR META 1: 8 EXPERIENCIAS ---")
            for exp in experiments_meta1:
                PROB_MUTATION = exp['mut']
                PROB_CROSSOVER = exp['cross']
                ELITE_SIZE = exp['elite']
                
                print(f"\n--- A EXECUTAR EXPERIENCIA {exp['id']}/8 ---")
                print(f"Mut:{PROB_MUTATION} | Cross:{PROB_CROSSOVER} | Elite:{ELITE_SIZE}")
                
                for i in range(n_runs):
                    print(f" -> Repeticao {i+1}/{n_runs}...")
                    random.seed(seeds[i])
                    bests = evolution(GENOTYPE_SIZE)
                    
                    with open(f"log_meta1_exp{exp['id']}_run{i}.txt", 'w') as f:
                        for b in bests:
                            f.write(f"{b[1]}\t{SHAPE}\t{b[0]}\n")
        else:
            print("\n--- A TESTAR META 1 ---")
            resultados_finais = []
            for exp in experiments_meta1:
                exp_id = exp['id']
                exp_fit = 0
                exp_success = 0
                print(f" -> A analisar Exp {exp_id}...")
                
                for run in range(n_runs):
                    try:
                        filename = f"log_meta1_exp{exp_id}_run{run}.txt"
                        bests = load_bests(filename)
                        b = bests[-1]
                        ind = {'genotype': b[2], 'fitness': None}
                        
                        run_fit = 0
                        run_success = 0
                        
                        random.seed(seeds[run])
                        for i in range(TEST_EPISODES):
                            f, s = simulate(ind['genotype'], render_mode=render_mode, seed=seeds[i % len(seeds)])
                            run_fit += f
                            run_success += int(s)
                            
                        exp_fit += run_fit / TEST_EPISODES
                        exp_success += run_success / TEST_EPISODES
                    except FileNotFoundError:
                        pass
                    
                media_fit = exp_fit / n_runs
                media_acc = (exp_success / n_runs) * 100
                resultados_finais.append((exp_id, media_fit, media_acc))
                
            print("\n================ RESULTADOS DA META 1 ================")
            resultados_finais.sort(key=lambda x: x[1], reverse=True) 
            for res in resultados_finais:
                print(f"Exp {res[0]:>3} | Aptidao Media: {res[1]:>7.2f} | Accuracy: {res[2]:>5.2f}%")
            print("======================================================")

    else:
        shapes = [(nInputs, 12, nOutputs), (nInputs, 24, nOutputs), (nInputs, 16, 16, nOutputs)]
        objs = ['base', 'wind_1', 'wind_2']
        sels = ['tour3', 'tour5', 'roulette']
        crosses = ['uniform', '1point', 'arithmetic']
        muts = ['gauss', 'random', 'sign_flip']

        experiments = []
        exp_id = 1
        for s in shapes:
            for o in objs:
                for sel in sels:
                    for c in crosses:
                        for m in muts:
                            experiments.append({
                                'id': exp_id, 'shape': s, 'obj': o, 
                                'sel': sel, 'cross': c, 'mut': m
                            })
                            exp_id += 1

        if evolve:
            print(f"\n--- A INICIAR MEGA PIPELINE: {len(experiments)} EXPERIENCIAS ---")
            for exp in experiments:
                SHAPE = exp['shape']
                CURRENT_OBJ = exp['obj']
                CURRENT_SEL = exp['sel']
                CURRENT_CROSS = exp['cross']
                CURRENT_MUT = exp['mut']
                
                with open('worker_config.json', 'w') as f:
                    json.dump({'SHAPE': SHAPE, 'CURRENT_OBJ': CURRENT_OBJ, 'CURRENT_SEL': CURRENT_SEL, 'CURRENT_CROSS': CURRENT_CROSS, 'CURRENT_MUT': CURRENT_MUT}, f)

                GENOTYPE_SIZE = 0
                for idx in range(1, len(SHAPE)):
                    GENOTYPE_SIZE += SHAPE[idx-1] * SHAPE[idx]

                print(f"\n--- A EXECUTAR EXPERIENCIA {exp['id']}/{len(experiments)} ---")
                print(f"[{SHAPE}] | Obj:{CURRENT_OBJ} | Sel:{CURRENT_SEL} | Cross:{CURRENT_CROSS} | Mut:{CURRENT_MUT}")
                
                for i in range(n_runs):
                    print(f" -> Repeticao {i+1}/{n_runs}...")
                    random.seed(seeds[i])
                    bests = evolution(GENOTYPE_SIZE)
                    
                    with open(f"log_mega_exp{exp['id']}_run{i}.txt", 'w') as f:
                        for b in bests:
                            f.write(f"{b[1]}\t{SHAPE}\t{b[0]}\n")
                            
        else:
            print("\n--- A TESTAR MEGA PIPELINE ---")
            resultados_finais = []
            
            for exp in experiments:
                exp_id = exp['id']
                
                with open('worker_config.json', 'w') as f:
                    json.dump({'SHAPE': exp['shape'], 'CURRENT_OBJ': exp['obj'], 'CURRENT_SEL': exp['sel'], 'CURRENT_CROSS': exp['cross'], 'CURRENT_MUT': exp['mut']}, f)
                
                exp_fit = 0
                exp_success = 0
                print(f" -> A analisar Exp {exp_id}...")
                
                for run in range(n_runs):
                    try:
                        filename = f"log_mega_exp{exp_id}_run{run}.txt"
                        bests = load_bests(filename)
                        b = bests[-1]
                        ind = {'genotype': b[2], 'fitness': None}
                        
                        run_fit = 0
                        run_success = 0
                        
                        random.seed(seeds[run])
                        for i in range(TEST_EPISODES):
                            f, s = simulate(ind['genotype'], render_mode=render_mode, seed=seeds[i % len(seeds)])
                            run_fit += f
                            run_success += int(s)
                            
                        exp_fit += run_fit / TEST_EPISODES
                        exp_success += run_success / TEST_EPISODES
                    except FileNotFoundError:
                        pass
                    
                media_fit = exp_fit / n_runs
                media_acc = (exp_success / n_runs) * 100
                resultados_finais.append((exp_id, media_fit, media_acc))
                
            print("\n================ RESULTADOS DA MEGA PIPELINE ================")
            resultados_finais.sort(key=lambda x: x[1], reverse=True) 
            for res in resultados_finais:
                print(f"Exp {res[0]:>3} | Aptidao Media: {res[1]:>7.2f} | Accuracy: {res[2]:>5.2f}%")
            print("=============================================================")