"""Student-facing route tests: no live Chroma or Neo4j needed."""
import json
import pandas as pd
import pytest
from app import app
import agent
import auth
import student_profiles as p


@pytest.fixture
def client(tmp_path, monkeypatch):
    info=tmp_path/'model_info.json'; info.write_text(json.dumps({'cutoff_day':224}))
    data=tmp_path/'data.csv'; pd.DataFrame({'code_module':['AAA','BBB']}).to_csv(data,index=False)
    monkeypatch.setattr(p,'INFO',info); monkeypatch.setattr(p,'DATA',data)
    monkeypatch.setattr(p,'DB',tmp_path/'student_advisor.db')
    monkeypatch.setattr(auth, 'STORAGE', tmp_path)
    monkeypatch.setattr(auth, 'USERS_PATH', tmp_path / 'users.json')
    monkeypatch.setattr(auth, 'SESSIONS_PATH', tmp_path / 'sessions.json')
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client


def valid():
    return dict(full_name='Test Student',course='Data Science',average_score=70,attendance_percentage=85,
                study_hours_per_week=10,submitted_assignments=4,missed_assignments=1,
                platform_activity=250,previous_attempts=0,cutoff_day=224)


def sign_in(client, email='student@example.com', password='secret-pass'):
    created = client.post('/auth/signup', json={'email': email, 'password': password})
    assert created.status_code in (201, 409)
    logged = client.post('/auth/login', json={'email': email, 'password': password})
    assert logged.status_code == 200
    return logged.json['user']


def test_initial_screen(client):
    res=client.get('/gui'); assert res.status_code==200
    assert b'Student Performance Advisor' in res.data and b'id="question"' in res.data
    assert b'Load Existing Student' not in res.data and b'id="load"' not in res.data
    assert b'id="health"' not in res.data and b'id="quick"' not in res.data
    assert client.get('/',headers={'Accept':'text/html'}).status_code==302
    assert client.get('/').is_json


def agent_result(**overrides):
    result = {
        'answer': 'Python functions',
        'sources': ['python.txt'],
        'logs': [{'iteration': 1, 'action': 'final_answer', 'tool_input': None, 'tool_output': None}],
        'iteration_count': 1,
        'predicted_score': None,
        'asked_for_input': False,
    }
    result.update(overrides)
    return result


def test_general_rag_without_profile(client,monkeypatch):
    monkeypatch.setattr(agent,'run_agent',lambda question, context=None: agent_result())
    r=client.post('/chat',json={'question':'Find study materials about Python'}).json
    assert r['answer']=='Python functions' and r['route']=='LangGraph' and not r.get('needs_profile')


def test_graph_without_profile(client,monkeypatch):
    monkeypatch.setattr(agent,'run_agent',lambda question, context=None: agent_result(answer='Prerequisites for Machine Learning: Python', sources=[]))
    r=client.post('/chat',json={'question':'What are the prerequisites for Machine Learning?'}).json
    assert 'prerequisites' in r['answer'].lower() and not r.get('needs_profile')


def test_form_only_when_needed(client,monkeypatch):
    monkeypatch.setattr(agent,'run_agent',lambda question, context=None: agent_result(
        answer='Please provide your submitted assignments, missed assignments, platform activity, and previous attempts.',
        asked_for_input=True, sources=[]))
    for q in ['Predict my academic performance','What is my academic risk?','Why is my performance low?','How can I improve my performance?','Show my assessment history','What is my average score?','Am I at risk?']:
        r=client.post('/chat',json={'question':q}); assert r.status_code==200 and r.json['needs_profile']


def test_profile_validation(client):
    assert client.post('/student/profile',json=valid()).status_code==401
    sign_in(client)
    r=client.post('/student/profile',json={**valid(),'average_score':120,'study_hours_per_week':-1,'attendance_percentage':-10})
    assert r.status_code==400 and set(r.json['errors'])=={'average_score','study_hours_per_week','attendance_percentage'}


def test_login_restores_saved_data_without_a_student_id(client,monkeypatch):
    seen=[]
    monkeypatch.setattr(agent,'run_agent',lambda question, context=None: seen.append(context) or agent_result(answer='Predicted score is 70.0', predicted_score=70.0, sources=[]))
    user=sign_in(client)
    assert client.post('/student/profile',json=valid()).status_code==201
    assert p.load_profile_for_user(user['user_id'])['average_score']==70
    assert client.get('/student/session').json['profile_context']['course']=='Data Science'
    r=client.post('/chat',json={'question':'Predict my performance','student_id':'123'})
    assert r.json['predicted_score']==70.0
    assert seen[-1]['submitted_assignments']==4 and seen[-1]['course']=='Data Science'
    assert 'student_id' not in seen[-1]
    client.post('/auth/logout')
    assert client.get('/student/session').json['profile_context'] is None
    client.post('/chat',json={'question':'Predict my performance'})
    assert seen[-1] is None
    sign_in(client)
    assert client.post('/chat',json={'question':'Predict my performance'}).json['predicted_score']==70.0
    assert seen[-1]['submitted_assignments']==4


def test_unavailable_services(client,monkeypatch):
    def fail(*a,**k): raise RuntimeError('private exception')
    monkeypatch.setattr(agent,'run_agent',fail)
    for q in ['Find study materials about Python','What are the prerequisites for Machine Learning?']:
        r=client.post('/chat',json={'question':q}); assert r.status_code==503 and 'private exception' not in r.json['error']
    sign_in(client, email='unavailable@example.com')
    client.post('/student/profile',json=valid())
    r=client.post('/chat',json={'question':'Predict my performance'}); assert r.status_code==503 and 'private exception' not in r.json['error']


def test_unknown_and_empty(client,monkeypatch):
    monkeypatch.setattr(agent,'run_agent',lambda question, context=None: agent_result(answer='I can help with academic performance, study materials, and course relationships.', sources=[]))
    assert 'academic performance' in client.post('/chat',json={'question':'Tell me about the weather'}).json['answer']
    assert client.post('/chat',json={'question':' '}).status_code==400


def test_free_subject_is_optional_and_not_a_model_feature(client):
    for index, subject in enumerate(['Data Science', 'Mathematics', '', 'الرياضيات']):
        user=sign_in(client, email=f'subject{index}@example.com')
        r=client.post('/student/profile',json={**valid(),'course':subject})
        assert r.status_code==201
        profile=p.load_profile_for_user(user['user_id'])
        assert profile['course']==subject
        assert list(p.profile_features(profile).columns)==p.FEATURES
        assert 'code_module' not in p.FEATURES and len(p.FEATURES)==5
    r=client.post('/student/profile',json={**valid(),'course':'x'*101})
    assert r.status_code==400 and 'course' in r.json['errors']

def test_subject_does_not_change_prediction_features(client):
    a,_=p.validate_profile({**valid(),'course':'Python'})
    b,_=p.validate_profile({**valid(),'course':'Statistics'})
    pd.testing.assert_frame_equal(p.profile_features(a),p.profile_features(b))

def test_subject_used_for_study_materials(client,monkeypatch):
    seen=[]
    monkeypatch.setattr(agent,'run_agent',lambda question, context=None: seen.append(context) or agent_result(answer='Review the Python study guide.', sources=['python_basics.txt']))
    sign_in(client, email='python@example.com')
    assert client.post('/student/profile',json={**valid(),'course':'Python'}).status_code==201
    r=client.post('/chat',json={'question':'Why is my performance low and which materials should I review?'})
    assert r.status_code==200 and seen[-1]['course']=='Python' and r.json['sources']==['python_basics.txt']
