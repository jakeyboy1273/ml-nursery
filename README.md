# ML Nursery

Sandbox for figuring out how to use PyTorch for basic things!

At the moment, it is just an extremely state-of-the-art temperature predictor for Glasgow.

## Usage
Using UV and Docker, so ensure both are installed

Run with `docker-compose exec dev uv run main.py`

## To-do
- save the training data rather than downloading it every time
- take into account another data point (e.g. humidity)
- predict rain (much more useful!)
