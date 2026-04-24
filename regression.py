def predict(x, w, b):
    """Returns predicted value using y = w*x + b"""
    return w * x + b


def calculate_mse(y_true, y_pred):
    """Returns Mean Squared Error between actual and predicted values"""
    n = len(y_true)
    error_sum = 0

    for i in range(n):
        error = y_true[i] - y_pred[i]
        error_sum += error ** 2

    return error_sum / n


def calculate_r2(y_true, y_pred):
    """Returns R² score using MSE"""
    mean_y = sum(y_true) / len(y_true)

    sse = 0  # Sum of Squared Errors
    sst = 0  # Total Sum of Squares

    for i in range(len(y_true)):
        sse += (y_true[i] - y_pred[i]) ** 2
        sst += (y_true[i] - mean_y) ** 2

    return 1 - (sse / sst)


def display_report(x_values, y_true, w, b):
    """Displays predictions, MSE, and R² score"""

    y_pred = []
    for x in x_values:
        y_pred.append(predict(x, w, b))

    mse = calculate_mse(y_true, y_pred)
    r2 = calculate_r2(y_true, y_pred)

    print("Predictions :", y_pred)
    print("MSE         :", mse)
    print("R² Score    :", r2)


# Test Data
x_values = [1, 2, 3, 4, 5]
y_true   = [2.1, 3.9, 6.2, 7.8, 10.1]
w, b     = 2, 0.1

# Run
display_report(x_values, y_true, w, b)