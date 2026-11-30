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


def intent(question):
    text = question.lower()
    if re.search(r'\b(weather|lottery|celebrity gossip|football scores)\b', text):
        return 'unknown'
    if re.search(r'\b(prerequisites?|related courses?|depends on|course relationships?)\b', text):
        return 'neo4j'
    personal = bool(re.search(r'\b(my|me|i|mine)\b', text))
    academic = bool(re.search(r'\b(performance|risk|grades?|scores?|assessment|assignments?|attendance|activity|clicks|courses|study hours|pass|fail|improve)\b', text))
    if (personal and academic) or re.search(r'\b(predict|prediction)\b.*\b(performance|risk|grades?|result|outcome)\b',text) or re.search(r'\b(assessment history|average score|student activity)\b',text):
        if re.search(r'\b(history|average|attendance|activity|clicks|study hours|assignments|list my courses)\b',text) and not re.search(r'\b(predict|risk|improve|why|recommend)\b',text):
            return 'database'
        return 'ml'
    if re.search(r'\b(explain|what is|what are|how to learn|study materials?|resources?|tutorial|teach me|define|tell me about|learn|study)\b',text):
        return 'rag'
    return 'unknown'


def rag_answer(question):
    result = agent.search_documents(question)
    chunks = result.get('retrieved_chunks')
    # Cosine-distance threshold is a heuristic, not a proof of relevance.
    if chunks is not None:
        matched = [c for c in chunks if c.get('distance',1) <= .65]
        return {'answer': '\n\n'.join(c['content'] for c in matched) or 'I could not find reliable information about this topic in the available study materials.',
                'sources': list(dict.fromkeys(c['source'] for c in matched)), 'route':'RAG Search'}
    return {'answer': result.get('answer') or 'I could not find reliable information about this topic in the available study materials.',
            'sources': result.get('sources',[]), 'route':'RAG Search'}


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


def handle_chat(body):
    q = body.get('question')
    if not isinstance(q,str) or not q.strip():
        return {'error':'Please enter a question.'},400
    q=q.strip()
    if len(q)>2000:
        return {'error':'Please keep your question under 2,000 characters.'},400
    route=intent(q)
    try:
        if route=='rag':
            return rag_answer(q),200
        if route=='neo4j':
            return agent.execute_question(q),200
        if route=='unknown':
            return {'answer':UNKNOWN},200
        current=profile_context()
        # Explicit existing ID remains supported for clients of the old /chat API.
        if body.get('student_id') is not None:
            sid=str(body['student_id']).strip()
            if sid.startswith('SPA-'):
                if not current or current['student_id'] != sid:
                    return {'error':'Load your saved profile first.'},400
            elif sid.isdigit():
                current={'kind':'existing','student_id':sid,'module':body.get('module'),'presentation':body.get('presentation')}
            else:
                return {'error':'Enter a valid student ID.'},400
        if not current:
            cutoff,_=profiles.model_context()
            return {'answer':NEED_PROFILE,'needs_profile':True,'cutoff_day':cutoff},200
        if current['kind']=='new':
            p=profiles.load_profile(current['student_id'])
            if route=='database':
                return {'answer':{'average_score':p['average_score'],'attendance_percentage':p['attendance_percentage'], 'study_hours_per_week':p['study_hours_per_week'],'submitted_assignments':p['submitted_assignments'],'missed_assignments':p['missed_assignments'],'total_clicks':p['platform_activity'], 'note':'Self-reported summary, not an official assessment history.'}},200
            answer=profiles.predict_profile(p)
            result={'answer':answer,'recommendations':profiles.recommendations(p)}
            course=p['course']
        else:
            sid, module, presentation = current['student_id'],current.get('module'),current.get('presentation')
            # Canonical queries ensure older rule-based agent routes personal requests correctly.
            if route=='database':
                canonical='Show my average score' if 'average' in q.lower() else ('Show my activity' if re.search(r'activity|click',q,re.I) else 'Show my assessment history')
                result=agent.execute_question(canonical,sid,module,presentation)
                if re.search(r'\b(attendance|study hours)\b',q,re.I):
                    return {'answer':'Attendance and study hours are not recorded in the OULAD data.'},200
                return result,200
            result=agent.execute_question('Predict my academic performance',sid,module,presentation)
            course=module
        # Combined personal advice + RAG. OULAD module codes are anonymized;
        # do not invent a mapping to the educational documents.
        if re.search(r'\b(materials?|review|study|resources?)\b',q,re.I):
            topic=agent.find_course(q)
            # Free-text subject names are used only for document retrieval.
            # Ignore old anonymized OULAD module codes.
            if not topic and current['kind']=='new' and course and not re.fullmatch(r'[A-G]{3}', course.upper()):
                topic=course
            if topic:
                try:
                    extra=rag_answer('Study materials about '+topic)
                    result['study_materials']=extra['answer']; result['sources']=extra['sources']
                except Exception:
                    result['study_materials']='The study-material search service is currently unavailable.'
            else:
                result['study_materials']='Tell me the topic you want to review (for example Python or Statistics), and I can search the available materials.'
        return result,200
    except ValueError as e:
        if 'earlier model' in str(e):
            return {'error':str(e)},400
        if route in ('ml','database') and ('student' in str(e).lower() or 'enrollment' in str(e).lower()):
            return {'error':'We could not find a unique student enrollment. Load a valid student ID and select its module and presentation.'},400
        return {'error':friendly_error(route),'status':'service_unavailable'},503
    except Exception:
        return {'error':friendly_error(route),'status':'service_unavailable'},503


def friendly_error(route):
    return {'rag':'The study-material search service is currently unavailable. Please try again later.',
            'neo4j':'The course relationship service is currently unavailable. Please try again later.',
            'ml':'The prediction service is currently unavailable. Please try again later.',
            'database':'The student records service is currently unavailable. Please try again later.'}.get(route,'The service is currently unavailable.')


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
