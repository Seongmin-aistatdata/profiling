if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    from interview_app.startup import launch
    raise SystemExit(launch())
