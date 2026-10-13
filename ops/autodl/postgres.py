# 封装数据准备命令共用的 PostgreSQL 管理员调用。
"""Administrative PostgreSQL calls shared by source preparation commands."""

import subprocess


# 执行命令并在非零退出时抛出错误。
def command(*args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


# 以 postgres 系统用户执行遇错即停的 SQL。
def psql(database, sql):
    return command(
        "runuser",
        "-u",
        "postgres",
        "--",
        "psql",
        "-X",
        "-v",
        "ON_ERROR_STOP=1",
        "-d",
        database,
        "-Atc",
        sql,
        capture_output=True,
    ).stdout.strip()
