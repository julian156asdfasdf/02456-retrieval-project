import subprocess
import sys


experiments = [1,2,3,4,5,6,7,11,12,13,14,15,16,17]

def main():

    experiments = [int(n) for n in sys.argv[1:]] or experiments

    for n in experiments:
        name = f'dpr_experiment_{n}'
        print(f'{name}')
        exit_code = subprocess.run([sys.executable, 'train.py', '--config-name', name])
        print(f'{name}: finished')



if __name__ == '__main__':
    main()
