import sys

command = sys.argv[1] if len(sys.argv) == 2 else ""
if command == "train":
    from .evaluate import main
    main()
elif command == "serve":
    import uvicorn
    uvicorn.run("dropout_model.app:app", host="127.0.0.1", port=8000)
else:
    sys.exit("Usage: python -m dropout_model train | serve")
