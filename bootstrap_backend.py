import os
import sys
import subprocess
import urllib.request

def install_pip():
    print("BOOTSTRAP: Attempting to download get-pip.py...")
    try:
        urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", "get-pip.py")
        print("BOOTSTRAP: Downloading successful. Installing pip...")
        subprocess.check_call([sys.executable, "get-pip.py", "--user"])
        print("BOOTSTRAP: Pip installed successfully.")
        return True
    except Exception as e:
        print(f"BOOTSTRAP: Failed to download/install pip: {e}")
        return False

def find_pip():
    # Check user path
    user_bin = os.path.expanduser("~/.local/bin")
    if user_bin not in os.environ["PATH"]:
        os.environ["PATH"] += os.path.pathsep + user_bin
    
    try:
        import pip
        return [sys.executable, "-m", "pip"]
    except ImportError:
        try:
            subprocess.check_call(["pip", "--version"])
            return ["pip"]
        except:
            if install_pip():
                return [sys.executable, "-m", "pip"]
    return None

def install_and_run():
    pip_cmd = find_pip()
    if not pip_cmd:
        print("CRITICAL: No pip found and could not install it.")
        # Attempt to run anyway
    else:
        print(f"Using pip command: {pip_cmd}")
        try:
            subprocess.check_call(pip_cmd + ["install", "--user", "flask", "flask-cors", "pandas", "scikit-learn", "numpy"])
            print("Dependencies installed successfully.")
        except Exception as e:
            print(f"Installation failed: {e}")

    print("Starting api.py...")
    # Add user bin to path for child process
    user_bin = os.path.expanduser("~/.local/bin")
    os.environ["PATH"] += os.path.pathsep + user_bin
    os.system(f"{sys.executable} -u api.py")

if __name__ == "__main__":
    install_and_run()
