#@title T_g для 2x9 и 4x4 (путь (i)) и повтор скана изотерм 2x6. Результаты пишутся на Drive по ходу счёта
# Одна ячейка Colab. Два процесса на двух ядрах: (1) 2x9; (2) 4x4, затем 2x6.
# Оценка: 2x9 - 2-3 часа (20-30 минут на плотность), 4x4 - около часа, 2x6 - около получаса.
# При обрыве сеанса запустить ячейку ещё раз: готовые плотности 2x9 и 4x4 пропускаются, скан 2x6 начинается заново.
from google.colab import drive
drive.mount('/content/drive')
import glob, os, subprocess, time, zipfile

ROOT = '/content/drive/MyDrive/CVM_interface'
SRC = ROOT + '/paper3_universal'                    # здесь лежат оба архива
OUT = ROOT + '/paper_runs/tg_2026-12-09'            # сюда пишутся результаты и журналы
os.makedirs(OUT, exist_ok=True)


def find(name):                                     # архив по имени: в папке статьи, иначе поиском по CVM_interface
    p = os.path.join(SRC, name)
    hits = [p] if os.path.exists(p) else glob.glob(ROOT + '/**/' + name, recursive=True)
    assert hits, name + ': не найден в ' + ROOT
    return max(hits, key=os.path.getmtime)


for z in ('cvm-bulk-0.4.1.zip', 'cvm-bulk-pending-2026-12-09b.zip'):
    zipfile.ZipFile(find(z)).extractall('/content')
PKG = '/content/cvm-bulk'
D = PKG + '/examples/paper/degeneracy_isotherms'
print(subprocess.run(['python3', PKG + '/native/build.py', 'c'], capture_output=True, text=True).stdout)

OFFS = '0.002,0.005,0.01,0.015,0.02,0.03,0.04,0.05,0.06,0.08,0.10,0.125,0.15,0.20,0.25,0.30,0.40'
jobs = {
    'tg_2x9': f'python3 {D}/tg_fixed_density.py 9 m=0.3,0.4,0.2,0.5 refine=1 out={OUT}/tg_2x9.json',
    'tg_4x4_then_scan_2x6':
        f'python3 {D}/tg_fixed_density.py 4x4 m=0.0,0.2,0.4,0.6,0.8,0.1,0.3,0.5,0.7 refine=1 out={OUT}/tg_4x4.json; '
        f'cd {OUT} && python3 {D}/scan_isotherms.py 6 dth=0.004 offs={OFFS} && '
        f'python3 {D}/scan_isotherms.py 6 extend=1 h0=0.2 rmax=1.56',
}
procs = {k: subprocess.Popen(c, shell=True, stdout=open(f'{OUT}/{k}.log', 'a'), stderr=subprocess.STDOUT)
         for k, c in jobs.items()}
t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    print(f'--- {int((time.time() - t0) / 60)} мин')
    for k in jobs:
        lines = open(f'{OUT}/{k}.log').read().splitlines()
        print(k + ': ' + (lines[-1][:160] if lines else 'пока нет вывода'))
print('Готово. Файлы в', OUT)
