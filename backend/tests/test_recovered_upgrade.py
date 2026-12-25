"""Only use a newly created synthetic PostgreSQL database for this exercise."""

import uuid

import pytest
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from tests.analysis_support import ARGON2ID_HASH
from tests.conftest import TEST_DATABASE_URL, alembic_config, assert_is_test_database


def test_populated_upgrade_atomicity_and_guard():
    assert_is_test_database(TEST_DATABASE_URL)
    initial = make_url(TEST_DATABASE_URL)
    assert initial.host in {"localhost", "127.0.0.1", "postgres"}
    name = f"recover_{uuid.uuid4().hex}_test"
    bootstrap = create_engine(initial, isolation_level="AUTOCOMMIT", hide_parameters=True)
    with bootstrap.connect() as conn:
        conn.exec_driver_sql(f"CREATE DATABASE {name}")
    bootstrap.dispose()
    url = initial.set(database=name)
    cfg = alembic_config(url.render_as_string(hide_password=False))
    db = create_engine(url, hide_parameters=True)
    old = "15ac1e3270ef"
    command.upgrade(cfg, old)
    uid, wid, mid, jid = [uuid.uuid4() for _ in range(4)]
    with db.begin() as c:
        c.execute(
            text(
                "INSERT INTO users (id,email,password_hash,display_name,"
                "email_verified_at) VALUES (:id,'fixture@example.org',:digest,'Fixture',"
                "now())"
            ),
            dict(id=uid, digest=ARGON2ID_HASH),
        )
        c.execute(
            text("INSERT INTO workspaces(id,owner_id,name) VALUES (:id,:uid,'Personal')"),
            dict(id=wid, uid=uid),
        )
        c.execute(
            text(
                "INSERT INTO media_assets(id,workspace_id,storage_key,content_type,"
                "size_bytes,sha256,width,height,display_name) VALUES (:id,:wid,:key,"
                "'image/png',100,:digest,20,20,'test.png')"
            ),
            dict(
                id=mid, wid=wid, key=f"workspaces/{wid}/media/{mid}/original.png", digest=b"a" * 32
            ),
        )
        c.execute(
            text(
                "INSERT INTO analysis_jobs(id,workspace_id,media_asset_id,task,model_key,"
                "status,params,started_at,heartbeat_at,deadline_at,finished_at) VALUES "
                "(:id,:wid,:mid,'detection','historical','succeeded','{}',now(),now(),"
                "now(),now())"
            ),
            dict(id=jid, wid=wid, mid=mid),
        )
        c.execute(
            text(
                "INSERT INTO detections(job_id,ordinal,class_id,class_name,confidence,x1,"
                "y1,x2,y2) VALUES (:j,0,1,'example',.8,1,1,15,15)"
            ),
            dict(j=jid),
        )
    command.upgrade(cfg, "head")
    command.check(cfg)
    with db.begin() as c:
        assert c.execute(
            text(
                "SELECT u.id,w.id,m.id,j.id,j.progress,d.ordinal FROM users u JOIN "
                "workspaces w ON w.owner_id=u.id JOIN media_assets m ON "
                "m.workspace_id=w.id JOIN analysis_jobs j ON j.media_asset_id=m.id JOIN "
                "detections d ON d.job_id=j.id"
            )
        ).one() == (uid, wid, mid, jid, 100, 0)
    with pytest.raises(IntegrityError), db.begin() as c:
        c.execute(text("UPDATE users SET theme='light'"))
        c.execute(text("UPDATE analysis_jobs SET media_asset_id=gen_random_uuid()"))
    with db.begin() as c:
        assert c.scalar(text("SELECT theme FROM users")) == "dark"
    command.downgrade(cfg, old)
    with db.begin() as c:
        assert c.scalar(text("SELECT job_id FROM detections")) == jid
    command.upgrade(cfg, "head")
    with db.begin() as c:
        c.execute(text("UPDATE users SET theme='light'"))
        head = c.scalar(text("SELECT version_num FROM alembic_version"))
    with pytest.raises(RuntimeError, match="Recovery data present"):
        command.downgrade(cfg, old)
    with db.begin() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == head
        assert c.scalar(text("SELECT theme FROM users")) == "light"
    db.dispose()
