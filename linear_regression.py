from argparse import ArgumentParser
from dataclasses import dataclass
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Regression:
    coefficients: pd.Series
    predictions: pd.Series
    residuals: pd.Series
    variance: float
    standard_errors: pd.Series


def prepare_data(data, target):
    features = data.drop(columns=[target, "rownames"], errors="ignore")
    numeric = features.select_dtypes(include="number").columns
    categorical = features.columns.difference(numeric, sort=False)
    features[numeric] = features[numeric].fillna(features[numeric].median())
    features[categorical] = features[categorical].fillna("Не указано")
    features = features.loc[:, features.nunique() > 1]
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.columns.difference(numeric, sort=False).tolist()
    correlations = features[numeric].corr().abs()
    retained = []
    removed = []
    for name in numeric:
        if (correlations.loc[retained, name] > 0.9).any():
            removed.append(name)
        else:
            retained.append(name)

    features = pd.get_dummies(
        features.drop(columns=removed), columns=categorical, drop_first=True, dtype=float
    )
    transformed = {}
    for name in retained:
        values = features[name]
        if (values < 0).any():
            continue

        candidates = {"sqrt": np.sqrt(values)}
        if (values > 0).all():
            candidates["log"] = np.log(values)
        else:
            candidates["log1p"] = np.log1p(values)

        best_score = abs(values.corr(data[target]))
        for operation, candidate in candidates.items():
            score = abs(candidate.corr(data[target]))
            if score > best_score:
                features[name] = candidate
                transformed[name] = operation
                best_score = score

    return features, retained, removed, transformed


def fit_regression(features, target, variables):
    matrix = np.column_stack((np.ones(len(features)), features[variables].to_numpy(dtype=float)))
    names = ["const", *variables]
    degrees_of_freedom = len(features) - len(names)
    if degrees_of_freedom <= 0:
        raise ValueError("Число наблюдений должно превышать число коэффициентов.")
    if np.linalg.matrix_rank(matrix) < len(names):
        raise ValueError("Столбцы матрицы признаков линейно зависимы.")

    q, r = np.linalg.qr(matrix)
    projected_target = np.einsum("ij,i->j", q, target.to_numpy(dtype=float))
    coefficients = np.linalg.solve(r, projected_target)
    fitted_values = np.einsum("ij,j->i", matrix, coefficients)
    predictions = pd.Series(fitted_values, index=features.index, name="Прогноз")
    residuals = (target - predictions).rename("Остаток")
    variance = float(residuals @ residuals / degrees_of_freedom)
    r_inverse = np.linalg.solve(r, np.eye(len(names)))
    standard_errors = np.sqrt(variance * np.sum(r_inverse**2, axis=1))

    return Regression(
        pd.Series(coefficients, index=names, name="Коэффициент"),
        predictions,
        residuals,
        variance,
        pd.Series(standard_errors, index=names, name="Стандартная ошибка"),
    )


def coefficient_p_value(model, name):
    coefficient = model.coefficients[name]
    standard_error = model.standard_errors[name]
    if standard_error == 0:
        return 1.0 if coefficient == 0 else 0.0
    statistic = coefficient / standard_error
    return erfc(abs(statistic) / sqrt(2))


def backward_elimination(features, target, numeric, alpha=0.05):
    variables = features.columns.tolist()
    remaining = list(numeric)
    full_model = fit_regression(features, target, variables)
    model = full_model
    removed = []

    while remaining:
        p_values = {name: coefficient_p_value(model, name) for name in remaining}
        worst = max(p_values, key=p_values.get)
        if p_values[worst] < alpha:
            break
        removed.append((worst, p_values[worst]))
        remaining.remove(worst)
        variables.remove(worst)
        model = fit_regression(features, target, variables)

    return full_model, model, removed


def print_model(model):
    summary = pd.concat([model.coefficients, model.standard_errors], axis=1)
    summary["p-value"] = [coefficient_p_value(model, name) for name in summary.index]
    print(summary.to_string(float_format=lambda value: f"{value:.6g}"))
    print(f"Оценка дисперсии ошибок = {model.variance:.6g}")


def main():
    parser = ArgumentParser(description="Практическое задание 6. Линейная регрессия")
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("House_Price.csv"))
    parser.add_argument("--target", default="price", help="столбец с ценой дома")
    args = parser.parse_args()
    data = pd.read_csv(args.csv, keep_default_na=False, na_values=["", "NA", "N/A", "NaN", "nan"])
    data = data.replace([np.inf, -np.inf], np.nan)
    if args.target not in data or not pd.api.types.is_numeric_dtype(data[args.target]):
        parser.error(f"Нужен числовой столбец {args.target!r}.")
    data = data.dropna(subset=[args.target])

    features, numeric, correlated, transformed = prepare_data(data, args.target)
    target = data[args.target]
    print(f"Наблюдений: {len(data)}")
    print("Признаки, исключённые по корреляции:", ", ".join(correlated) or "нет")
    changes = [f"{operation}({name})" for name, operation in transformed.items()]
    print("Преобразования:", ", ".join(changes) or "нет")

    full_model, model, removed = backward_elimination(features, target, numeric)
    print("\nПолная модель")
    print_model(full_model)
    print("\nПервые пять наблюдений")
    fitted = pd.concat([target, full_model.predictions, full_model.residuals], axis=1)
    print(fitted.head().to_string(float_format=lambda value: f"{value:.2f}"))

    print("\nЧисловые признаки, исключённые по p-value:")
    if removed:
        for name, p_value in removed:
            print(f"{name} = {p_value:.6g}")
    else:
        print("нет")
    print("\nИтоговая модель")
    print_model(model)


if __name__ == "__main__":
    main()
