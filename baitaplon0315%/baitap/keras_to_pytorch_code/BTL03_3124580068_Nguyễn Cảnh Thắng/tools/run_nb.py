import sys, time, nbformat
from nbclient import NotebookClient
src, dst, cwd = sys.argv[1], sys.argv[2], sys.argv[3]
nb = nbformat.read(src, as_version=4)
t=time.time()
try:
    NotebookClient(nb, timeout=3000, kernel_name='python3', resources={'metadata':{'path':cwd}}).execute()
    print('OK', src, '%.0fs'%(time.time()-t))
except Exception as e:
    print('FAIL', src, str(e)[-1500:])
nbformat.write(nb, dst)
