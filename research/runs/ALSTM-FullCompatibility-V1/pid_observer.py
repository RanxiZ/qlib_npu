"""Fail-closed PID evidence helper. Offline proposal, not installed in shared FIFO."""
from pathlib import Path

def classify(pids, task_group, read_fields):
    # One /proc read per observed PID: avoid contradictory classifications.
    records = []
    for pid in pids:
        fields = read_fields(pid)
        records.append(dict(pid=pid, classification='unknown' if fields is None else
                            'own' if int(fields[2]) == task_group else 'external',
                            process_group=None if fields is None else int(fields[2]),
                            session=None if fields is None else int(fields[3]),
                            start_ticks=None if fields is None else fields[19]))
    return dict(records=records,
                reject=any(r['classification'] != 'own' for r in records))

def namespace_evidence(pid):
    root=Path('/proc')/str(pid)
    try:
        return dict(pid_namespace=str((root/'ns/pid').readlink()),
                    identifiers=[l for l in (root/'status').read_text().splitlines()
                                 if l.startswith(('Pid:', 'PPid:', 'NSpid:'))])
    except (FileNotFoundError,ProcessLookupError,PermissionError) as exc:
        return dict(error=type(exc).__name__)

if __name__ == '__main__':
    def fields(group):
        f=['0']*20;f[2]=str(group);f[3]=str(group);f[19]='123';return f
    for name, value, reject in [('own',fields(7),False),('foreign',fields(8),True),('vanished',None,True)]:
        calls=[]
        def read(pid):calls.append(pid);return value
        result=classify([12],7,read)
        assert result['reject']==reject and calls==[12]
    assert classify([],7,lambda _:None)['reject'] is False
    print('4 PID classification checks passed; vanished remains rejected; shared FIFO unchanged')
