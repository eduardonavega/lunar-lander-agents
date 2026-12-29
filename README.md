# Lunar Lander Agents

Two approaches to landing the Gymnasium `LunarLander-v3` spacecraft with continuous controls. Projects for the Fundamentals of Artificial Intelligence course at the University of Coimbra (2025/2026), based on the course's starter code, by **Eduardo Navega**, **João Palmeiro** and **Rodrigo Ceia**.

| File | Approach |
|---|---|
| `reactive_agent.py` | Rule-based agent: perceptions, actions and a prioritised production system |
| `evolutionary_agent.py` | Evolutionary algorithm that evolves the weights of a neural network controller |

## Results

**Reactive agent, with wind:** 56.7% successful landings over 1,000 episodes.

**Evolutionary agent:** best configuration (mutation 0.05, crossover 0.9, elitism), as measured in the project report.

| Trained without wind, tested | Successful landings |
|---|---:|
| Without wind | 96.8% |
| With wind | 65.2% |

Course reports, in Portuguese: [reactive agent](docs/report-reactive.pt.pdf), [evolutionary agent](docs/report-evolutionary.pt.pdf).

## Evolutionary algorithm

- Selection: tournament of 3 or 5, or roulette
- Crossover: uniform, one-point or arithmetic
- Mutation: Gaussian, random reset or sign flip
- Three fitness functions and three network shapes
- Parallel evaluation of the population with `multiprocessing`

## Run

```bash
pip install -r requirements.txt
python reactive_agent.py
python evolutionary_agent.py
```

In `evolutionary_agent.py`, set `evolve = True` to train and `False` to test saved runs. `meta_1` switches between the 8 hyperparameter experiments and the full grid of 243 combinations. Training logs are not included, so train before testing.
