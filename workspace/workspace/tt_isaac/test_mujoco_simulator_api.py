import json,os
import pytest
from fastapi.testclient import TestClient
from . import web,mujoco_simulator_jobs as jobs
from .storage import write_json
from .decplm_parameter_world import digest

@pytest.fixture
def client(tmp_path,monkeypatch):
 monkeypatch.setattr(web,'DATA',tmp_path)
 return TestClient(web.app),tmp_path

@pytest.mark.parametrize('body',[{'steps':0},{'steps':65},{'steps':True},{'steps':1.5},{'steps':2,'engine':'other'}])
def test_invalid_request_never_launches(client,monkeypatch,body):
 monkeypatch.setattr(jobs,'launch',lambda *a:pytest.fail('invalid request launched a worker'))
 assert client[0].post('/api/decplm/simulator/runs',json=body).status_code==422

def test_launch_returns_job(client,monkeypatch):
 def launch(data,steps,children):assert data==client[1] and steps==64;return dict(id='a'*16,state='queued')
 monkeypatch.setattr(jobs,'launch',launch)
 r=client[0].post('/api/decplm/simulator/runs',json={});assert r.status_code==202 and r.json()['state']=='queued'

def test_busy_does_not_launch(client,monkeypatch):
 def busy(*a):raise BlockingIOError('locked')
 monkeypatch.setattr(jobs,'launch',busy)
 assert client[0].post('/api/decplm/simulator/runs',json={}).status_code==409

def test_unknown_and_private_artifacts(client):
 assert client[0].get('/api/decplm/simulator/runs/unknown').status_code==404
 assert client[0].get('/api/decplm/simulator/runs/'+'a'*16+'/artifacts/status.json').status_code==404

def test_dead_worker_is_not_shown_running(client):
 p=client[1]/'simulator-runs'/('a'*16);p.mkdir(parents=True);write_json(p/'request.json',dict(steps=1));write_json(p/'status.json',dict(state='running',passed=False));write_json(p/'pid.json',dict(pid=os.getpid()))
 r=client[0].get('/api/decplm/simulator/runs/'+'a'*16).json();assert r['state']=='failed' and not r['passed']

def test_missing_audit_cannot_claim_success(client):
 p=client[1]/'simulator-runs'/('a'*16);p.mkdir(parents=True);write_json(p/'request.json',dict(steps=1));write_json(p/'status.json',dict(state='completed',passed=True,audit_sha256='wrong'))
 assert client[0].get('/api/decplm/simulator/runs/'+'a'*16).json()['passed'] is False

def test_completed_job_and_download(client):
 p=client[1]/'simulator-runs'/('a'*16);p.mkdir(parents=True);write_json(p/'request.json',dict(steps=1));write_json(p/'audit.json',dict(passed=True));write_json(p/'status.json',dict(state='completed',passed=True,audit_sha256=digest(p/'audit.json'),sources_sha256={'private':'value'}))
 r=client[0].get('/api/decplm/simulator/runs/'+'a'*16).json();assert r['passed'] and 'sources_sha256' not in r
 assert client[0].get('/api/decplm/simulator/runs/'+'a'*16+'/artifacts/audit.json').json()['passed']
