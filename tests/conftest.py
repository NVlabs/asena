import os

# the viewer's background tap (the mission SUB) never starts under test:
# each app build would otherwise spawn a daemon thread looping
# connect()/sleep(3) forever
os.environ.setdefault("CAPRA_VIEWER_TAPS", "0")
