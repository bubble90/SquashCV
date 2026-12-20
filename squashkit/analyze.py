"""Analyze a squash video: court, both players and the ball.

python analyze.py match.mp4 --start 25 --seconds 8 --out rally.json
"""

from pipeline.analyze import main

if __name__ == "__main__":
    main()
