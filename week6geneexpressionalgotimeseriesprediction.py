
# ============================================================
# GENE EXPRESSION PROGRAMMING (GEP)
# APPLICATION IN TIME SERIES PREDICTION
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# ============================================================
# 1. GENERATE SYNTHETIC NONLINEAR TIME SERIES
# ============================================================

np.random.seed(42)
random.seed(42)

t = np.linspace(0, 50, 500)

series = (
    np.sin(t)
    + 0.5 * np.cos(2 * t)
    + np.random.normal(0, 0.05, len(t))
)

plt.figure(figsize=(12, 4))
plt.plot(t, series, color='blue')
plt.title("Original Time Series Data")
plt.xlabel("Time")
plt.ylabel("Value")
plt.grid(True)
plt.show()

# ============================================================
# 2. CREATE SLIDING WINDOW DATASET
# ============================================================

def create_dataset(data, lag=3):

    X, y = [], []

    for i in range(len(data) - lag):

        X.append(data[i:i+lag])
        y.append(data[i+lag])

    return np.array(X), np.array(y)


lag = 3

X, y = create_dataset(series, lag)

# Training and testing split

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ============================================================
# 3. DEFINE GEP FUNCTIONS AND TERMINALS
# ============================================================

FUNCTIONS = ['+', '-', '*', '/']

TERMINALS = ['x0', 'x1', 'x2']

all_symbols = FUNCTIONS + TERMINALS

# Protected division

def safe_div(a, b):

    return np.divide(
        a,
        b,
        out=np.ones_like(a, dtype=float),
        where=np.abs(b) > 1e-8
    )

# ============================================================
# 4. GEP EXPRESSION EVALUATION
# ============================================================

def evaluate_tree(chromosome, x0, x1, x2):

    stack = []

    for gene in reversed(chromosome):

        if gene == 'x0':
            stack.append(x0)

        elif gene == 'x1':
            stack.append(x1)

        elif gene == 'x2':
            stack.append(x2)

        elif gene in FUNCTIONS:

            if len(stack) < 2:
                continue

            a = stack.pop()
            b = stack.pop()

            if gene == '+':
                stack.append(a + b)

            elif gene == '-':
                stack.append(a - b)

            elif gene == '*':
                stack.append(a * b)

            elif gene == '/':
                stack.append(safe_div(a, b))

    if len(stack) == 0:
        return np.zeros_like(x0, dtype=float)

    result = stack[-1]

    return np.nan_to_num(
        result,
        nan=0.0,
        posinf=1e6,
        neginf=-1e6
    )

# ============================================================
# 5. INITIALIZE GEP PARAMETERS
# ============================================================

population_size = 100

chromosome_length = 7

generations = 100

mutation_rate = 0.2

# Initialize random population

population = [
    [
        random.choice(all_symbols)
        for _ in range(chromosome_length)
    ]
    for _ in range(population_size)
]

# ============================================================
# 6. FITNESS FUNCTION
# ============================================================

def get_fitness(chromosome, X_data, y_true):

    predictions = evaluate_tree(
        chromosome,
        X_data[:, 0],
        X_data[:, 1],
        X_data[:, 2]
    )

    mse = np.mean(
        (predictions - y_true) ** 2
    )

    fitness = 1.0 / (1.0 + mse)

    return fitness

# ============================================================
# 7. GEP EVOLUTIONARY ALGORITHM
# ============================================================

best_chrom = None

best_fit = -1

fitness_history = []

for gen in range(generations):

    fitnesses = [
        get_fitness(chrom, X_train, y_train)
        for chrom in population
    ]

    # Find best chromosome

    max_idx = np.argmax(fitnesses)

    if fitnesses[max_idx] > best_fit:

        best_fit = fitnesses[max_idx]

        best_chrom = population[max_idx][:]

    fitness_history.append(best_fit)

    # Roulette wheel selection

    fits = np.array(fitnesses)

    probs = fits / np.sum(fits)

    selected_indices = np.random.choice(
        len(population),
        size=population_size,
        p=probs
    )

    population = [
        population[i][:]
        for i in selected_indices
    ]

    # Mutation

    for chrom in population:

        if random.random() < mutation_rate:

            mutate_idx = random.randint(
                0,
                chromosome_length - 1
            )

            chrom[mutate_idx] = random.choice(
                all_symbols
            )

    if (gen + 1) % 10 == 0:

        print(
            f"Generation {gen+1}: "
            f"Best Fitness = {best_fit:.6f}"
        )

# ============================================================
# 8. DISPLAY BEST GEP CHROMOSOME
# ============================================================

print("\n================================")
print("GEP TRAINING COMPLETED")
print("================================")

print("Best Chromosome:", best_chrom)

print("Best Fitness:", best_fit)

# ============================================================
# 9. FITNESS CONVERGENCE GRAPH
# ============================================================

plt.figure(figsize=(10, 4))

plt.plot(
    fitness_history,
    color='green',
    linewidth=2
)

plt.title("GEP Fitness Convergence")
plt.xlabel("Generation")
plt.ylabel("Best Fitness")

plt.grid(True)
plt.show()

# ============================================================
# 10. TEST DATA PREDICTION
# ============================================================

test_predictions = evaluate_tree(
    best_chrom,
    X_test[:, 0],
    X_test[:, 1],
    X_test[:, 2]
)

# ============================================================
# 11. PERFORMANCE EVALUATION
# ============================================================

mse = mean_squared_error(
    y_test,
    test_predictions
)

rmse = np.sqrt(mse)

mae = mean_absolute_error(
    y_test,
    test_predictions
)

r2 = r2_score(
    y_test,
    test_predictions
)

print("\n========== PERFORMANCE METRICS ==========")

print("MSE  :", mse)

print("RMSE :", rmse)

print("MAE  :", mae)

print("R2   :", r2)

# ============================================================
# 12. ACTUAL VS PREDICTED GRAPH
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    y_test,
    label='Actual Data',
    color='blue',
    linewidth=2
)

plt.plot(
    test_predictions,
    label='GEP Predicted Data',
    color='orange',
    linestyle='--',
    linewidth=2
)

plt.title(
    "Time Series Prediction Using GEP"
)

plt.xlabel("Time Steps")

plt.ylabel("Predicted Values")

plt.legend()

plt.grid(True)

plt.show()

# ============================================================
# 13. PREDICTION ERROR GRAPH
# ============================================================

errors = y_test - test_predictions

plt.figure(figsize=(12, 4))

plt.plot(
    errors,
    color='purple'
)

plt.axhline(
    y=0,
    color='black',
    linestyle='--'
)

plt.title("GEP Prediction Error")

plt.xlabel("Time Steps")

plt.ylabel("Error")

plt.grid(True)

plt.show()

# ============================================================
# 14. FUTURE TIME SERIES PREDICTION
# ============================================================

future_steps = 10

last_values = list(series[-lag:])

future_predictions = []

for i in range(future_steps):

    x0 = np.array([last_values[-3]])

    x1 = np.array([last_values[-2]])

    x2 = np.array([last_values[-1]])

    prediction = evaluate_tree(
        best_chrom,
        x0,
        x1,
        x2
    )[0]

    future_predictions.append(prediction)

    last_values.append(prediction)

print("\n========== FUTURE FORECAST ==========")

for i, value in enumerate(future_predictions):

    print(
        f"Future Step {i+1}: {value:.5f}"
    )

# ============================================================
# 15. FUTURE FORECAST VISUALIZATION
# ============================================================

future_time = np.arange(
    len(series),
    len(series) + future_steps
)

plt.figure(figsize=(12, 5))

plt.plot(
    np.arange(len(series)),
    series,
    label='Historical Data',
    color='blue'
)

plt.plot(
    future_time,
    future_predictions,
    'ro--',
    label='Future Predictions'
)

plt.title("GEP Future Time Series Forecasting")

plt.xlabel("Time")

plt.ylabel("Value")

plt.legend()

plt.grid(True)

plt.show()

# ============================================================
# 16. SAVE PREDICTION RESULTS
# ============================================================

results = pd.DataFrame({

    'Actual': y_test,

    'Predicted': test_predictions,

    'Error': errors

})

results.to_csv(
    'GEP_Time_Series_Results.csv',
    index=False
)

print("\nPrediction results saved successfully!")

# ============================================================
# 17. SAVE FUTURE FORECAST
# ============================================================

future_df = pd.DataFrame({

    'Future_Step': range(1, future_steps + 1),

    'Predicted_Value': future_predictions

})

future_df.to_csv(
    'GEP_Future_Predictions.csv',
    index=False
)

print("Future predictions saved successfully!")

# ============================================================
# END OF GEP TIME SERIES PREDICTION
# ============================================================

print("\nALL PROGRAMS EXECUTED SUCCESSFULLY!")
