import argparse
import yaml
import os
import paramiko
from next_research.utils.clidb_query_10min import extract_clidb


def clidb_query(args, password):
    '''query function for clidb data extraction
    args: contains query start and end time, agent numbers in comma separated string as well as username
    password: user's HPC password for accessing w-clim01 server'''
    commands = ['cd /nesi/project/niwa03661/next/next_research/scripts/query',
                'export CLIDB_USERNAME=network_optimization',
                'export CLIDB_PASSWORD=Pq3AwcesBk',
                'source ~/.bashrc',
                'conda activate /nesi/project/niwa03661/my_conda_env',
                f'python main_clidb_query.py --start_time {args.start_time} --end_time {args.end_time}  '
                f'--agent_numbers {args.agent_numbers} --output_folder {args.output_folder}'
                ]
    command = ' \n '.join(commands)
    client = paramiko.client.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    is_ssh = False
    is_venv_ready = False
    while not is_venv_ready:
        try:
            client.connect(f'w-clim01.maui.niwa.co.nz', username=f'{args.username}', password=f'{password}')
            is_ssh = True
        except Exception as msg:
            print(f"================Caught exception when 'ssh w-clim01': {msg}================", flush=True)
            continue
        command_num = 0
        while is_ssh:
            try:
                stdin, stdout, stderr = client.exec_command(command)
                # for line in stdout.readlines():
                #     print(line)
                exit_status = stdout.channel.recv_exit_status()
                if exit_status == 0:
                    # print("Query completed")
                    is_venv_ready = True
                    break
                else:
                    print(f"Error: exit_status {exit_status}")
                    for line in stderr.readlines():
                        print(line)
                    continue
            except Exception as msg:
                print(f"================Caught exception when execute {commands[command_num]}: {msg}================", flush=True)
                continue
    client.close()

if __name__ == "__main__":
    """
    main script for clidb query, how to use
    - log into w-clim01
    - define environmental variables CLIDB_USERNAME and CLIDB_PASSWORD
    - conda activate environment
    - cd to the script folder
    - run python main_clidb_query.py --agent_numbers='3243,21963,25162,25354,26117'
    """
    parser = argparse.ArgumentParser(description='Arguments')
    parser.add_argument('--start_time', type=str, default='20100101_00:30:00',
                        help="the start date for data retrieval, format YYYYMMDD_HH24:MI:SS")
    parser.add_argument('--end_time', type=str, default='20230701_00:00:00',
                        help="the end date for data retrieval, format YYYYMMDD_HH24:MI:SS")
    parser.add_argument('--agent_numbers', type=str, default=None,
                        help="the agent numbers of all locations for data retrieval, e.g. 18183,17067")
    parser.add_argument('--output_folder', type=str, default="/nesi/project/niwa03661/operational_nowcasting/data/observations/raw/",
                        help="destination folder for saving the file")

    args, unknown = parser.parse_known_args()
    args.start_time = args.start_time.replace("_", " ")
    args.end_time = args.end_time.replace("_", " ")

    extract_clidb(
        output_fname=args.output_folder,
        start_time=args.start_time,
        end_time=args.end_time,
        host="dbcli.niwa.local",
        port=1521,
        name="clidb",
        agents=args.agent_numbers
    )
