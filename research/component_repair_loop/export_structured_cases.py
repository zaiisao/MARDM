"""Export compact per-source native results from resumable server batches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORE = Path('/disk3/jaehoon/component_repair_loop_20261220')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['structured_posterior', 'structured_speed', 'structured_clearance', 'structured_margin', 'structured_nonlinear'])
    parser.add_argument('split', choices=['development', 'confirmation_S', 'prior_R'])
    args = parser.parse_args()
    folder = STORE / f'{args.stage}_native_{args.split}'
    files = sorted(folder.glob('*.json'))
    if not files:
        raise SystemExit(f'No completed batches in {folder}')
    rows = []
    for path in files:
        rows.extend(json.loads(path.read_text()))
    keys = sorted({f'{label}.{metric}' for row in rows for label in ('P0', 'baseline', 'structured')
                   for metric in row[label]})
    output = HERE / 'results' / f'{args.stage}_cases_{args.split}.csv'
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['source_id', *keys])
        writer.writeheader()
        for row in rows:
            writer.writerow({'source_id': row['id'], **{f'{label}.{metric}': value
                for label in ('P0', 'baseline', 'structured') for metric, value in row[label].items()}})
    manifest = [{'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in files]
    (HERE / 'manifests' / f'{args.stage}_{args.split}_batches.json').write_text(
        json.dumps({'sources': len(rows), 'batches': manifest}, indent=2) + '\n')


if __name__ == '__main__':
    main()
