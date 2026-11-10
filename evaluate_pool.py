"""Evaluate a saved AlphaQCM formula pool on the validation split."""
import argparse
import ast
import json
import math
from pathlib import Path
import re

import torch

from alphagen.config import OPERATORS
from alphagen.data.expression import Constant, Expression, Feature, Ref
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.stock_data import FeatureType, StockData


OPERATORS_BY_NAME = {operator.__name__: operator for operator in [Constant, *OPERATORS]}
FEATURES_BY_NAME = {f'_field_{field.name.lower()}': field for field in FeatureType}


def parse_expression(expression):
    def convert(node):
        if isinstance(node, ast.Name) and node.id in FEATURES_BY_NAME:
            return Feature(FEATURES_BY_NAME[node.id])
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = convert(node.operand)
            if type(value) in (int, float):
                return -value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            operator = OPERATORS_BY_NAME.get(node.func.id)
            if operator is not None:
                return operator(*(convert(arg) for arg in node.args))
        raise ValueError(f'Invalid AlphaQCM expression: {expression}')

    parsed = convert(ast.parse(re.sub(r'\$(\w+)', r'_field_\1', expression), mode='eval').body)
    if not isinstance(parsed, Expression):
        raise ValueError(f'Invalid AlphaQCM expression: {expression}')
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pool', type=Path)
    parser.add_argument('--instruments', default='csi300')
    parser.add_argument('--start', default='2019-01-01')
    parser.add_argument('--end', default='2019-12-31')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    pool = json.loads(args.pool.read_text())
    exprs = [parse_expression(expr) for expr in pool['exprs']]
    weights = pool['weights']
    if not exprs or len(exprs) != len(weights) or not all(map(math.isfinite, weights)):
        raise ValueError('Expected a nonempty pool with one finite weight per formula')
    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -20) / close - 1
    data = StockData(args.instruments, args.start, args.end,
                     device=torch.device(args.device), label_horizon=20)
    calculator = QLibStockDataCalculator(data, target)
    ic = calculator.calc_pool_IC_ret(exprs, weights)
    rank_ic = calculator.calc_pool_rIC_ret(exprs, weights)
    if not all(map(math.isfinite, (ic, rank_ic))):
        raise ValueError('Non-finite validation metrics')
    metrics = {'ic': ic, 'rank_ic': rank_ic, 'sessions': data.n_days, 'factors': len(exprs)}
    args.output.write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics))


if __name__ == '__main__':
    main()
