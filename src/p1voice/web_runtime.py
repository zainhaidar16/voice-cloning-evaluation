# [AI] Bounded web inference worker. No paid inference API. [/AI]
from __future__ import annotations
import os,re,subprocess,sys,time,tempfile
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[2]

def memory_budget():
    """Return real container constraints where exposed; no guessed GPU."""
    for limit,usage in (("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"),("/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            n=int(Path(limit).read_text().strip())
            if 0<n<1<<60:return n,int(Path(usage).read_text().strip())
        except (ValueError,OSError):pass
    v=psutil.virtual_memory()
    return int(v.total),int(v.total-v.available)

def launch_test(ws,group,models,durations,basis,progress=print,timeout=900):
    # Same hosted app, one isolated process per test. Keep app alive on OOM risk.
    args=[sys.executable,str(ROOT/"scripts/run_web_test.py"),"--workspace",str(ws),
        "--dataset",group[0],"--speaker",group[1],"--language",group[2],
        "--models",*models,"--durations",*map(str,durations),"--basis",basis]
    with tempfile.TemporaryFile(mode="w+b") as log:
        proc=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
          env={**os.environ,"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"})
        start=time.monotonic();last=0
        try:
            while proc.poll() is None:
                limit,used=memory_budget()
                # Allow time to terminate; leave headroom for Streamlit and the OS.
                if used>limit*0.94 and limit<12*1024**3:
                    proc.terminate();raise RuntimeError("The hosting server reached its RAM limit before inference finished. No score was generated.")
                if time.monotonic()-start>timeout:
                    proc.terminate();raise RuntimeError("The actual CPU test exceeded the 15-minute timeout.")
                if time.monotonic()-last>15:
                    progress(f"Running on CPU · {int(time.monotonic()-start)} seconds elapsed");last=time.monotonic()
                time.sleep(.2)
            log.seek(0)
            output=log.read().decode("utf-8","replace")
            if proc.returncode!=0:
                missing=re.search(r'''ModuleNotFoundError: No module named ['"]([A-Za-z0-9_.-]+)['"]''',output)
                if missing:raise RuntimeError("Missing server dependency: "+missing.group(1))
                raise RuntimeError("Model worker failed (exit "+str(proc.returncode)+"). Check model dependencies and server resources.")
            paths=[s.split("=",1)[1] for s in output.splitlines() if s.startswith("RUN_DIRECTORY=")]
            if not paths:raise RuntimeError("The model worker returned no run record.")
            path=Path(paths[-1]).resolve()
            if not path.is_relative_to(Path(ws).resolve()/"runs"):raise RuntimeError("Invalid run output directory")
            return path
        finally:
            if proc.poll() is None:
                proc.kill();proc.wait()

def ensure_runtime(progress=print):
    """Install the compatible CPU wheel on the Streamlit server, not the visitor's computer."""
    from importlib.util import find_spec
    from importlib import invalidate_caches
    import platform
    if all(find_spec(name) is not None for name in ('torch','torchaudio','qwen_tts','transformers')):
        return
    progress("Preparing the model engine on the server…")
    def install(label, packages):
        with tempfile.TemporaryFile(mode='w+b') as log:
            try:
                subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir','--prefer-binary',*packages],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
                log.seek(0); lines=log.read().decode('utf-8','replace').splitlines()
                message=next((x for x in reversed(lines) if 'ERROR:' in x),'Installation did not complete.')
                raise RuntimeError(f"{label} could not be installed on Python {platform.python_version()} ({platform.machine()}): {message[:140]}") from e
    # The CPU-only index chooses matching Torch/TorchAudio wheels compatible with
    # the actual host's Python and platform. Do not request a literal +cpu build.
    if not all(find_spec(name) is not None for name in ('torch','torchaudio')):
        install('PyTorch CPU runtime',['--index-url','https://download.pytorch.org/whl/cpu','torch>=2.6,<3','torchaudio>=2.6,<3'])
        invalidate_caches()
    install('Qwen model engine',['qwen-tts==0.1.1'])
    invalidate_caches()
    # Verify both imports inside a child process to keep model memory out of the UI.
    probe=subprocess.run([sys.executable,'-c','import torch,torchaudio; from qwen_tts import Qwen3TTSModel; print(torch.__version__)'],capture_output=True,text=True,timeout=120)
    if probe.returncode!=0:
        message=probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else 'Import failed.'
        raise RuntimeError(f"Model engine could not initialize: {message[:180]}")
    progress("Model engine installed on the server")
