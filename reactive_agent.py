import gymnasium as gym
import numpy as np

# --- Configurações do Ambiente ---
ENABLE_WIND = True
WIND_POWER = 15.0
TURBULENCE_POWER = 0.0
GRAVITY = -10.0
RENDER_MODE = None
EPISODES = 1000

# --- Limiares (Thresholds) para Discretização do Estado ---
X_ALIGN_THRESH = 0.1      # Tolerância para considerar a nave alinhada no eixo X
Y_HIGH_THRESH = 0.75      # Limite para considerar a nave a grande altitude
Y_LOW_THRESH = 0.2        # Limite para considerar a nave perto do solo
VEL_X_THRESH = 0.1        # Tolerância para a velocidade lateral
Y_VEL_THRESH = -0.45      # Limite de velocidade vertical (queda rápida)
TILT_THRESH = 0.1         # Tolerância de inclinação da nave
VEL_ANG_THRESH = 0.1      # Tolerância da velocidade de rotação
ACT_MAIN_HIGH = 1.0       # Potência máxima do motor principal
ACT_MAIN_LOW = 0.55       # Potência média do motor principal
ACT_MAIN_LAND = 0.35      # Potência suave para a aterragem final
ACT_ROT = 0.75            # Potência dos motores laterais para rotação

# Criação do ambiente de simulação
env = gym.make("LunarLander-v3", render_mode=RENDER_MODE, 
    continuous=True, gravity=GRAVITY, 
    enable_wind=ENABLE_WIND, wind_power=WIND_POWER, 
    turbulence_power=TURBULENCE_POWER)

def check_successful_landing(observation):
    """Verifica se as condições de aterragem bem sucedida foram cumpridas."""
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

def simulate(env_instance, steps=1000, seed=None, policy=None):    
    """Executa um episódio de simulação aplicando as ações do agente."""
    observ, _ = env_instance.reset(seed=seed)
    for step in range(steps):
        action = policy(observ)
        observ, _, term, trunc, _ = env_instance.step(action)
        if term or trunc:
            break
    success = check_successful_landing(observ)
    return step, success

# ==========================================
# 1. PERCEÇÕES (Sensores)
# Transformam o estado contínuo em variáveis booleanas
# ==========================================
def pos_x_negative(obs): return obs[0] < -X_ALIGN_THRESH
def pos_x_positive(obs): return obs[0] > X_ALIGN_THRESH
def pos_x_aligned(obs): return -X_ALIGN_THRESH <= obs[0] <= X_ALIGN_THRESH

def pos_y_high(obs): return obs[1] > Y_HIGH_THRESH
def pos_y_low(obs): return Y_LOW_THRESH < obs[1] <= Y_HIGH_THRESH
def pos_y_near_ground(obs): return obs[1] <= Y_LOW_THRESH

def vel_x_negative(obs): return obs[2] < -VEL_X_THRESH
def vel_x_positive(obs): return obs[2] > VEL_X_THRESH
def vel_x_stable(obs): return -VEL_X_THRESH <= obs[2] <= VEL_X_THRESH

def vel_y_fast_drop(obs): return obs[3] < Y_VEL_THRESH
def vel_y_slow_drop(obs): return Y_VEL_THRESH <= obs[3] < 0
def vel_y_rising(obs): return obs[3] > 0

def orient_tilted_left(obs): return obs[4] > TILT_THRESH
def orient_tilted_right(obs): return obs[4] < -TILT_THRESH
def vel_ang_left(obs): return obs[5] > VEL_ANG_THRESH
def vel_ang_right(obs): return obs[5] < -VEL_ANG_THRESH

def contact_leg_left(obs): return obs[6] == 1
def contact_leg_right(obs): return obs[7] == 1

# ==========================================
# 2. AÇÕES (Atuadores)
# Retornam o vetor [Motor_Principal, Motores_Laterais]
# ==========================================
def act_idle(): return np.array([0.0, 0.0])
def act_main_high(): return np.array([ACT_MAIN_HIGH, 0.0])
def act_main_low(): return np.array([ACT_MAIN_LOW, 0.0])
def act_main_landing(): return np.array([ACT_MAIN_LAND, 0.0])
def act_rot_right(): return np.array([0.0, ACT_ROT])
def act_rot_left(): return np.array([0.0, -ACT_ROT])
def act_main_rot_right(): return np.array([ACT_MAIN_LOW, ACT_ROT])
def act_main_rot_left(): return np.array([ACT_MAIN_LOW, -ACT_ROT])

# ==========================================
# 3. SISTEMA DE PRODUÇÕES (Agente Reativo)
# Hierarquia de regras priorizadas de cima para baixo
# ==========================================
def reactive_agent(obs):
    # Prioridade 1: Segurança Vertical (evitar colisão a alta velocidade)
    if vel_y_fast_drop(obs) and pos_y_near_ground(obs): return act_main_high()
    if vel_y_fast_drop(obs) and pos_y_low(obs): return act_main_high()
    if pos_y_high(obs) and vel_y_fast_drop(obs): return act_main_high()
    if vel_y_slow_drop(obs) and pos_y_near_ground(obs) and not pos_x_aligned(obs): return act_main_high()
    
    # Prioridade 2: Estabilização de Orientação (manter a nave direita)
    if orient_tilted_left(obs) and not vel_ang_right(obs): return act_rot_right()
    if orient_tilted_right(obs) and not vel_ang_left(obs): return act_rot_left()
    
    # Prioridade 3: Correção de Trajetória e Alinhamento Horizontal (combate ao vento)
    if pos_x_negative(obs) and vel_x_negative(obs): return act_rot_right()
    if pos_x_positive(obs) and vel_x_positive(obs): return act_rot_left()
    if pos_x_negative(obs) and vel_x_positive(obs): return act_idle()
    if pos_x_positive(obs) and vel_x_negative(obs): return act_idle()
    if pos_x_negative(obs) and vel_x_stable(obs): return act_main_rot_right()
    if pos_x_positive(obs) and vel_x_stable(obs): return act_main_rot_left()
    if pos_x_aligned(obs) and vel_x_negative(obs): return act_rot_right()
    if pos_x_aligned(obs) and vel_x_positive(obs): return act_rot_left()
    
    # Prioridade 4: Gestão de Descida Suave
    if pos_y_high(obs) and vel_y_slow_drop(obs): return act_main_low()
    if pos_y_high(obs) and vel_y_rising(obs): return act_idle()
    
    # Prioridade 5: Aterragem Final
    if vel_y_slow_drop(obs) and pos_y_near_ground(obs) and pos_x_aligned(obs): return act_main_landing()
    
    # Prioridade 6: Ajustes no Solo (desligar ou corrigir ao tocar com pernas)
    if contact_leg_left(obs) and contact_leg_right(obs): return act_idle()
    if contact_leg_left(obs) and not contact_leg_right(obs): return act_rot_right()
    if contact_leg_right(obs) and not contact_leg_left(obs): return act_rot_left()
    
    # Ação por defeito
    return act_idle()

# Ciclo principal de execução
if __name__ == "__main__":
    success = 0.0
    steps = 0.0

    for i in range(EPISODES):
        st, su = simulate(env, steps=1000000, policy=reactive_agent)
        
        if su:
            steps += st
        success += su
        
        if success > 0:
            print(f"Média de passos das aterragens bem sucedidas: {steps / success * 100:.2f}")
        print(f"Taxa de sucesso: {success / (i + 1) * 100:.2f}%")

    env.close()