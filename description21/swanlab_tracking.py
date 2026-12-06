"""Online experiment tracking with a local scalar journal, independent of torch."""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


class SwanLabTracker:
    def __init__(self, args, run_dir):
        self.root = Path(run_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run = None
        self.state = {'mode': 'disabled' if args.no_swanlab else 'starting'}
        self._save_status()
        if args.no_swanlab:  # reserved for an explicitly requested exception
            return
        try:
            import swanlab
        except ImportError as error:
            raise RuntimeError('请先在训练 Python 安装 swanlab>=0.10.4,<0.11 并完成登录。') from error
        self.run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=args.swanlab_name or self.root.name,
            config=vars(args), mode='online', on_online_error='raise',
            settings=swanlab.Settings(interactive=False), logdir=str(self.root / 'swanlog'),
        )
        self.state.update(mode='online', url=self.run.get_url(), state='running')
        self._save_status()
        print('[SwanLab] ' + self.state['url'], flush=True)

    def _save_status(self):
        path = self.root / 'swanlab_status.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)

    def log(self, metrics, step, prefix):
        data = {f'{prefix}/{name}': _finite(value) for name, value in metrics.items()}
        # Persist first, so a cloud failure does not erase the exact scalar values.
        event = {'step': int(step), 'metrics': data,
                 'recorded_at': dt.datetime.now(dt.timezone.utc).isoformat()}
        with (self.root / 'metric_events.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        if self.run is not None:
            self.run.log({key: value for key, value in data.items() if value is not None}, step=int(step))

    def finish(self):
        if self.run is not None:
            self.run.finish()
            self.state['state'] = 'finished'
            self._save_status()
