# [AI] Optional command-line equivalent of the dashboard's setup button. [/AI]
import argparse,os
from p1voice.dashboard import workspace
from p1voice.local_setup import setup
p=argparse.ArgumentParser()
p.add_argument("--language",choices=["de","en"],default="de")
a=p.parse_args()
os.environ["P1_LOCAL_TESTING"]="1"
setup(workspace(),language=a.language)
