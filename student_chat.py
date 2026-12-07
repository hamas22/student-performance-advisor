"""Chat orchestration; preserves existing agent and prediction services."""
import secrets
import os
from flask import jsonify, request
import agent
import student_profiles as profiles
from auth import COOKIE_NAME, user_from_token

WELCOME = 'Hello! I am your Student Performance Advisor. You can ask me about your academic performance, study materials, course prerequisites, and ways to improve.'
NEED_PROFILE = 'To answer this personal academic question, I need some information about your academic performance.'
UNKNOWN = 'I can help with academic performance, study materials, course prerequisites, and student analytics.'


def current_account():
    """The account behind the login cookie. The browser sends this on every request."""
    return user_from_token(request.cookies.get(COOKIE_NAME))


def account_profile():
    user = current_account()
    if not user:
        return None
    return profiles.load_profile_for_user(user['user_id'])


def profile_context():
    profile = account_profile()
    if not profile:
        return None
    return {
        'course': profile.get('course') or '',
        'full_name': profile.get('full_name') or '',
        'cutoff_day': profile['cutoff_day'],
    }


def chat_context():
    """Academic values for the logged-in account. The chat message does not carry a student id."""
    profile = account_profile()
    if not profile:
        return None
    return {
        'submitted_assignments': profile['submitted_assignments'],
        'missed_assignments': profile['missed_assignments'],
        'platform_activity': profile['platform_activity'],
        'previous_attempts': profile['previous_attempts'],
        'course': profile.get('course') or '',
    }


def handle_chat(body):
    q = body.get('question')
    if not isinstance(q, str) or not q.strip():
        return {'error': 'Please enter a question.'}, 400
    q = q.strip()
    if len(q) > 2000:
        return {'error': 'Please keep your question under 2,000 characters.'}, 400
    context = chat_context()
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
    # Academic values stay in SQLite and are found from the login cookie.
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
        user = current_account()
        if not user:
            return jsonify(error='Log in before saving your academic data.'),401
        try:
            p, errors=profiles.validate_profile(body)
            if errors:
                return jsonify(errors=errors),400
            profiles.save_profile(p, user['user_id'])
            return jsonify(profile_context=profile_context()),201
        except Exception:
            app.logger.exception('Profile save failed')
            return jsonify(error='Your profile could not be saved. Please try again.'),503
