"""Bootstrap the optional MySQL rule database from the checked-in SQL script."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pymysql
from dotenv import load_dotenv
from pymysql.constants import CLIENT

load_dotenv()


def bootstrap_rule_database(*, force: bool = False) -> None:
    if not force:
        raise RuntimeError("初始化脚本包含 DROP TABLE；确认目标实例后使用 --force")

    user = os.getenv("KNOWLEDGE_DB_USER", "").strip()
    password = os.getenv("KNOWLEDGE_DB_PASSWORD", "")
    if not user or not password:
        raise RuntimeError("缺少 KNOWLEDGE_DB_USER 或 KNOWLEDGE_DB_PASSWORD")

    sql_path = Path(__file__).with_name("waterknow.sql")
    sql_script = sql_path.read_text(encoding="utf-8")
    connection = pymysql.connect(
        host=os.getenv("KNOWLEDGE_DB_HOST", "127.0.0.1"),
        port=int(os.getenv("KNOWLEDGE_DB_PORT", "3306")),
        user=user,
        password=password,
        charset="utf8mb4",
        connect_timeout=int(os.getenv("KNOWLEDGE_DB_CONNECT_TIMEOUT_SECONDS", "10")),
        read_timeout=int(os.getenv("KNOWLEDGE_DB_READ_TIMEOUT_SECONDS", "30")),
        write_timeout=int(os.getenv("KNOWLEDGE_DB_READ_TIMEOUT_SECONDS", "30")),
        client_flag=CLIENT.MULTI_STATEMENTS,
        autocommit=False,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(sql_script)
            while cursor.nextset():
                pass
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="初始化可选的 MySQL 业务规则数据库")
    parser.add_argument(
        "--force",
        action="store_true",
        help="确认允许脚本删除并重建 waterknow 中的表",
    )
    args = parser.parse_args()
    bootstrap_rule_database(force=args.force)
    print("waterknow.sql 执行完成")


if __name__ == "__main__":
    main()
