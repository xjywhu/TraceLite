import shlex


class EditAwareEnvironment:
    def __init__(self, environment, memory_policy):
        self.environment = environment
        self.policy = memory_policy.policy
        self.project_root = memory_policy.transformer.project_root

    def __getattr__(self, name):
        return getattr(self.environment, name)

    def repository_digest(self):
        result = self.environment.execute(
            {"command": "python -c " + shlex.quote(PROBE)},
            cwd=self.project_root, timeout=120)
        value = result["output"].strip()
        if (result["returncode"] or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)):
            raise RuntimeError("repository file-change probe failed")
        return value

    def execute(self, action, *args, **kwargs):
        watch = self.policy.state["edit_stage_started"] is None
        before = self.repository_digest() if watch else None
        try:
            return self.environment.execute(action, *args, **kwargs)
        finally:
            if watch:
                after = self.repository_digest()
                self.policy.record_file_change(action.get("tool_call_id"), before, after)

PROBE = r'''
import hashlib, os, stat, subprocess
def git(*args):
    return subprocess.check_output(['git', '--no-optional-locks', *args], stderr=subprocess.DEVNULL)
h = hashlib.sha256()
h.update(git('diff', '--no-ext-diff', '--no-textconv', '--binary', 'HEAD', '--'))
for raw in sorted(set(git('ls-files', '--others', '--exclude-standard', '-z').split(b'\0'))):
    if not raw:
        continue
    path = os.fsdecode(raw)
    info = os.lstat(path)
    h.update(raw + b'\0' + str(stat.S_IMODE(info.st_mode)).encode() + b'\0')
    if stat.S_ISLNK(info.st_mode):
        h.update(os.fsencode(os.readlink(path)))
    elif stat.S_ISREG(info.st_mode):
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(1048576), b''):
                h.update(block)
    h.update(b'\0')
print(h.hexdigest())
'''
