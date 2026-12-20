"""Manually resume the suspended component repair workflow."""
import sys
from pathlib import Path

if __name__ == '__main__':
    if (Path(__file__).resolve().parent / 'SUSPENDED').exists():
        if '--reactivate' not in sys.argv:
            raise SystemExit('Component repair is suspended. Explicit --reactivate is required.')
        sys.argv.remove('--reactivate')
    if '--legacy' in sys.argv:
        sys.argv.remove('--legacy')
        from continuation_pipeline import main
    else:
        from structured_controller import main
    main()
