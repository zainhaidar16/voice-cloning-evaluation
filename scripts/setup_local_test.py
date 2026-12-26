# [AI] Optional command-line equivalent of the dashboard's setup button. [/AI]
import argparse,os
from p1voice.dashboard import workspace
from p1voice.local_setup import setup
p=argparse.ArgumentParser()
p.add_argument("--reviewed-german-consent",action="store_true")
a=p.parse_args()
os.environ["P1_LOCAL_TESTING"]="1"
setup(workspace(),approved=a.reviewed_german_consent)
