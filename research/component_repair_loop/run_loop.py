"""Resume the current bounded component-repair sequence.

Use --legacy to access the earlier controller and its historical queues.
"""
import sys

if __name__ == '__main__':
    if '--legacy' in sys.argv:
        sys.argv.remove('--legacy')
        from continuation_pipeline import main
    else:
        from structured_controller import main
    main()
