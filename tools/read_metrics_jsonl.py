import os
import json
import argparse
from typing import Dict, Any, List


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    if not os.path.isfile(path):
        print(f"File not found: {path}")
        return records
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception as e:
                print(f"Skipping malformed line: {e}")
    return records


def print_overall(records: List[Dict[str, Any]], title: str):
    print(f"\n=== {title} ===")
    if not records:
        print("(no records)")
        return
    # assume all records share same metric keys
    header_metrics = [
        'precision', 'recall', 'f1', 'iou', 'dsc', 'hd95', 'avg_hd', 'assd'
    ]
    header = ["epoch"] + header_metrics
    print("\t".join(header))
    for rec in records:
        epoch = rec.get('epoch', '-')
        overall = rec.get('overall', {})
        row = [str(epoch)]
        for m in header_metrics:
            v = overall.get(m, {})
            mean = v.get('mean', float('nan'))
            std = v.get('std', float('nan'))
            row.append(f"{mean:.4f}±{std:.4f}")
        print("\t".join(row))


def main():
    parser = argparse.ArgumentParser(description="Read train/valid metrics JSONL and print overall metrics per epoch")
    parser.add_argument('--run_dir', type=str, required=True, help="Directory containing train_metrics.jsonl and valid_metrics.jsonl")
    args = parser.parse_args()

    train_path = os.path.join(args.run_dir, 'train_metrics.jsonl')
    valid_path = os.path.join(args.run_dir, 'valid_metrics.jsonl')

    train_recs = load_jsonl(train_path)
    valid_recs = load_jsonl(valid_path)

    print_overall(train_recs, title='TRAIN overall metrics')
    print_overall(valid_recs, title='VALID overall metrics')


if __name__ == '__main__':
    main()


