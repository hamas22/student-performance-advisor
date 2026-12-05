"""Chat orchestration; preserves existing agent and prediction services."""
import re
import secrets
import os
from flask import jsonify, request, session
import pandas as pd
import agent
import student_profiles as profiles
from database import select_student

WELCOME = 'Hello! I am your Student Performance Advisor. You can ask me about your academic performance, study materials, course prerequisites, and ways to improve.'
NEED_PROFILE = 'To answer this personal academic question, I need some information about your academic performance.'
UNKNOWN = 'I can help with academic performance, study materials, course prerequisites, and student analytics.'


def profile_context():
    ref = session.get('student_profile')
    if not ref:
        return None
    if ref['kind'] == 'new':
        p = profiles.load_profile(ref['student_id'])
        if not p:
            session.pop('student_profile', None)
            return None
        return {**ref, 'course':p['course'], 'full_name':p['full_name'], 'cutoff_day':p['cutoff_day']}
    return ref


def chat_context(body):
    """Profile values the agent may pass into tools. None when the user has no profile."""
    current = profile_context()
    supplied = body.get('student_id')
    if supplied is not None:
        sid = str(supplied).strip()
        if sid.startswith('SPA-'):
            if not current or current['student_id'] != sid:
                return 'invalid_profile'
        elif sid.isdigit():
            current = {
                'kind': 'existing',
                'student_id': sid,
                'module': body.get('module'),
                'presentation': body.get('presentation'),
            }
        elif sid:
            return 'invalid_id'
    if not current:
        return None
    if current['kind'] == 'new':
        profile = profiles.load_profile(current['student_id'])
        if not profile:
            return None
        return {
            'submitted_assignments': profile['submitted_assignments'],
            'missed_assignments': profile['missed_assignments'],
            'platform_activity': profile['platform_activity'],
            'previous_attempts': profile['previous_attempts'],
            'course': profile.get('course') or '',
        }
    return {
        'student_id': str(current['student_id']),
        'module': current.get('module') or '',
        'presentation': current.get('presentation') or '',
    }


def handle_chat(body):
    q = body.get('question')
    if not isinstance(q, str) or not q.strip():
        return {'error': 'Please enter a question.'}, 400
    q = q.strip()
    if len(q) > 2000:
        return {'error': 'Please keep your question under 2,000 characters.'}, 400
    context = chat_context(body)
    if context == 'invalid_profile':
        return {'error': 'Load your saved profile first.'}, 400
    if context == 'invalid_id':
        return {'error': 'Enter a valid student ID.'}, 400
    try:
        result = agent.run_agent(q, context=context)
    except Exception:
        return {
            'error': 'The advisor is currently unavailable. Please try again later.',
            'status': 'service_unavailable',
        }, 503
    payload = {
        'answer': result.get('answer') or UNKNOWN,
        'logs': result.get('logs') or [],
        'iterations': result.get('iteration_count', 0),
        'sources': result.get('sources') or [],
        'route': 'LangGraph',
    }
    if result.get('predicted_score') is not None:
        payload['predicted_score'] = result['predicted_score']
    if result.get('asked_for_input') and not context:
        try:
            cutoff, _ = profiles.model_context()
        except Exception:
            cutoff = None
        payload.update(needs_profile=True, cutoff_day=cutoff, answer=payload['answer'] or NEED_PROFILE)
    return payload, 200


def register_profile_routes(app):
    # Session contains only a reference; academic values remain in local SQLite.
    app.secret_key = os.getenv('FLASK_SECRET_KEY') or secrets.token_hex(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax', MAX_CONTENT_LENGTH=32768)

    @app.get('/student/session')
    def current_profile():
        try:
            return jsonify(profile_context=profile_context())
        except Exception:
            return jsonify(error='Your profile could not be loaded.'),503

    @app.get('/student/form-options')
    def form_options():
        try:
            cutoff,_=profiles.model_context()
            return jsonify(cutoff_day=cutoff)
        except Exception:
            return jsonify(error='Student profile setup is currently unavailable.'),503

    @app.post('/student/profile')
    def create_profile():
        body=request.get_json(silent=True) or {}
        if not isinstance(body,dict):
            return jsonify(error='Invalid profile.'),400
        try:
            p, errors=profiles.validate_profile(body)
            if errors:
                return jsonify(errors=errors),400
            sid=profiles.save_profile(p)
            session['student_profile']={'kind':'new','student_id':sid}
            return jsonify(profile_context=profile_context()),201
        except Exception:
            app.logger.exception('Profile save failed')
            return jsonify(error='Your profile could not be saved. Please try again.'),503

    @app.post('/student/load')
    def load_student():
        body=request.get_json(silent=True) or {}
        sid=str(body.get('student_id') or '').strip()
        try:
            if re.fullmatch(r'SPA-[0-9a-f]{32}',sid):
                p=profiles.load_profile(sid)
                if not p:
                    return jsonify(error='We could not find a student with this ID. You can create a new profile instead.'),404
                session['student_profile']={'kind':'new','student_id':sid}
            elif sid.isdigit() and len(sid)<=16:
                rows=select_student(sid,body.get('module') or None,body.get('presentation') or None)
                if len(rows)>1:
                    options=rows[['code_module','code_presentation']].drop_duplicates().to_dict('records')
                    return jsonify(enrollments=options),409
                row=rows.iloc[0]
                session['student_profile']={'kind':'existing','student_id':sid,'module':str(row.code_module),'presentation':str(row.code_presentation)}
            else:
                return jsonify(error='Enter a valid student ID or saved SPA profile ID.'),400
            return jsonify(profile_context=profile_context())
        except ValueError:
            return jsonify(error='We could not find a student with this ID. You can create a new profile instead.'),404
        except Exception:
            return jsonify(error='The student records service is currently unavailable.'),503

    @app.post('/student/session/clear')
    def clear_profile():
        session.pop('student_profile',None)
        return jsonify(profile_context=None)
