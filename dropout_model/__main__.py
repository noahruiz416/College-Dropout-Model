import argparse

parser = argparse.ArgumentParser(prog="python -m dropout_model")
parser.add_argument("command", choices=["train", "serve"])
parser.add_argument("--port", type=int, default=8000, help="port of the website (default: 8000)")
options = parser.parse_args()

if options.command == "train":
    from .evaluate import main
    main()
else:
    import uvicorn
    uvicorn.run("dropout_model.app:app", host="127.0.0.1", port=options.port)
