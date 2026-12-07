"""Student-facing browser chat. Run: ./.venv/bin/python gui.py"""
import os
from pathlib import Path
from flask import render_template_string
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Student Performance Advisor</title>
<style>
:root{
  color-scheme: light;
  --primary: #5b21b6;
  --primary-dark: #3b0764;
  --primary-deep: #2e1065;
  --primary-light: #f5f3ff;
  --primary-subtle: #ede9fe;
  --primary-border: #7c3aed;
  --primary-gradient: linear-gradient(135deg, #6d28d9 0%, #5b21b6 55%, #4c1d95 100%);
  --primary-glow: 0 12px 30px -4px rgba(76, 29, 149, 0.45), 0 4px 14px rgba(91, 33, 182, 0.28);
  --sky-bg: linear-gradient(180deg, #b49af7 0%, #c9b7fc 38%, #e8dffc 72%, #f5f0fd 100%);
  --bg: #f8f6fc;
  --card-bg: #ffffff;
  --ink: #1b1035;
  --muted: #5e5374;
  --muted-purple: #6d5b8e;
  --line: #dfd3f8;
  --user-bubble: linear-gradient(135deg, #6d28d9 0%, #5b21b6 50%, #4c1d95 100%);
}
*{box-sizing:border-box}
body{
  margin: 0;
  background: var(--sky-bg);
  color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  overflow-x: hidden;
  min-height: 100dvh;
}
button,input,textarea,select{font:inherit}
button{cursor:pointer}
button:disabled{opacity:.48;cursor:default}
button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{
  outline: 3px solid #c4b5fd;
  outline-offset: 2px;
}

/* Shell container */
.app-shell{
  position: relative;
  width: 100%;
  min-height: 100dvh;
  display: flex;
  flex-direction: column;
}

/* ---------------- WELCOME VIEW ---------------- */
.welcome-view{
  position: fixed;
  inset: 0;
  z-index: 50;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  align-items: center;
  padding: 0;
  background: var(--sky-bg);
  overflow: hidden;
  transition: opacity 0.55s cubic-bezier(0.16, 1, 0.3, 1), transform 0.55s cubic-bezier(0.16, 1, 0.3, 1), visibility 0.55s;
}
.welcome-view.hide{
  opacity: 0;
  transform: translateY(-24px) scale(0.98);
  pointer-events: none;
  visibility: hidden;
}

/* Cloud layers */
.cloud-layer{
  position: absolute;
  inset: 0;
  pointer-events: none;
  overflow: hidden;
}
.cloud-item{
  position: absolute;
  filter: drop-shadow(0 8px 16px rgba(139, 92, 246, 0.12));
}
.cloud-item.c-left{
  top: 6%;
  left: -20px;
  animation: floatCloudLeft 6s ease-in-out infinite alternate;
}
.cloud-item.c-right{
  top: 14%;
  right: -30px;
  animation: floatCloudRight 7s ease-in-out infinite alternate;
}
.cloud-item.c-bottom{
  top: 48%;
  left: 5%;
  opacity: 0.6;
  transform: scale(0.85);
  animation: floatCloudLeft 8s ease-in-out infinite alternate;
}
@keyframes floatCloudLeft{
  from{transform: translate(0, 0);}
  to{transform: translate(18px, -12px);}
}
@keyframes floatCloudRight{
  from{transform: translate(0, 0);}
  to{transform: translate(-20px, -14px);}
}

/* Robot Stage */
.hero-stage{
  margin-top: 8px;
  margin-bottom: 0;
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  z-index: 2;
  flex: 0 1 auto;
  min-height: 0;
  transition: transform 0.55s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.45s ease;
}
.welcome-view.hide .hero-stage{
  transform: translateY(-50px) scale(0.85);
  opacity: 0;
}
.floating-robot{
  animation: floatRobot 4s ease-in-out infinite;
  transform-origin: center center;
  filter: drop-shadow(0 22px 34px rgba(76, 29, 149, 0.3));
}
.robot-hero-svg{
  width: min(168px, 28vh);
  height: auto;
}
@keyframes floatRobot{
  0%, 100%{ transform: translateY(0px) rotate(0deg); }
  50%{ transform: translateY(-16px) rotate(1.2deg); }
}
.robot-shadow{
  width: 145px;
  height: 18px;
  background: radial-gradient(ellipse at center, rgba(109, 40, 217, 0.28) 0%, rgba(139, 92, 246, 0.1) 45%, transparent 70%);
  border-radius: 50%;
  margin-top: 10px;
  animation: pulseShadow 4s ease-in-out infinite;
}
@keyframes pulseShadow{
  0%, 100%{ transform: scale(1); opacity: 0.8; }
  50%{ transform: scale(0.8); opacity: 0.4; }
}

/* Welcome Seamless Full-Width Wave Bottom Sheet */
.welcome-wave-container{
  position: relative;
  z-index: 4;
  width: 100%;
  margin-top: auto;
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  min-height: 0;
  max-height: 68vh;
  transition: transform 0.6s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.5s ease;
}
.welcome-view.hide .welcome-wave-container{
  transform: translateY(100%);
  opacity: 0;
}
.wave-shape{
  width: 100%;
  height: 52px;
  flex: 0 0 52px;
  line-height: 0;
  overflow: hidden;
  margin-bottom: -1px;
  filter: drop-shadow(0 -8px 24px rgba(76, 29, 149, 0.1));
}
.wave-shape svg{
  width: 100%;
  height: 100%;
  display: block;
}
.welcome-sheet-body{
  background: #ffffff;
  width: 100%;
  padding: 2px 24px 20px;
  box-shadow: 0 20px 40px rgba(0, 0, 0, 0.05);
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
}
.welcome-inner{
  max-width: 480px;
  margin: 0 auto;
  text-align: center;
}
.welcome-badge{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: #f5f0ff;
  color: var(--primary);
  font-size: 11.5px;
  font-weight: 750;
  text-transform: uppercase;
  letter-spacing: 0.8px;
  padding: 6px 15px;
  border-radius: 9999px;
  border: 1.5px solid #d8b4fe;
  box-shadow: 0 2px 10px rgba(91, 33, 182, 0.08);
}
.welcome-inner h2{
  font-size: clamp(22px, 4vw, 28px);
  font-weight: 850;
  color: var(--ink);
  letter-spacing: -0.035em;
  margin: 8px 0 6px;
  line-height: 1.25;
}
.welcome-inner p{
  color: var(--muted);
  font-size: 14px;
  line-height: 1.45;
  margin: 0 auto 10px;
  max-width: 420px;
}
.start-btn{
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 10px;
  background: var(--primary-gradient);
  color: white;
  border: 0;
  border-radius: 9999px;
  padding: 12px 24px;
  font-size: 16px;
  font-weight: 750;
  letter-spacing: -0.01em;
  box-shadow: var(--primary-glow);
  transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
}
.start-btn:hover{
  transform: translateY(-2px);
  box-shadow: 0 16px 36px -4px rgba(76, 29, 149, 0.52);
  filter: brightness(1.06);
}
.start-btn:active{
  transform: translateY(0);
}
.start-btn svg{
  transition: transform 0.2s;
}
.start-btn:hover svg{
  transform: translateX(3px);
}
.auth-box{text-align:left;margin-top:2px}
.auth-tabs{display:flex;gap:8px;margin-bottom:12px}
.auth-tab{
  flex:1;
  border:1.5px solid var(--line);
  background:#fff;
  color:var(--muted);
  border-radius:999px;
  padding:9px 12px;
  font-weight:700;
}
.auth-tab.active{background:var(--primary-subtle);color:var(--primary);border-color:var(--primary-border)}
.auth-box .field{margin-bottom:10px;text-align:left}
.auth-box .field label{display:block;font-size:13px;font-weight:700;margin-bottom:5px;color:var(--ink)}
.auth-box .field input{
  width:100%;
  border:1.5px solid var(--line);
  border-radius:12px;
  padding:11px 14px;
  background:#fff;
  color:var(--ink);
}
.auth-box .error{min-height:0;margin:0 0 8px}
.auth-hello{margin:0 0 14px;color:var(--primary);font-weight:700}
.welcome-logout{margin:0 auto 14px}
#logout[hidden],#welcome-logout[hidden],#start-chat-btn[hidden],#auth-box[hidden],#auth-hello[hidden]{display:none!important}

/* ---------------- CHAT VIEW ---------------- */
.chat-view{
  display: flex;
  flex-direction: column;
  min-height: 100dvh;
  width: 100%;
  background: var(--bg);
  opacity: 0;
  transform: translateY(18px);
  pointer-events: none;
  transition: opacity 0.5s cubic-bezier(0.16, 1, 0.3, 1), transform 0.5s cubic-bezier(0.16, 1, 0.3, 1);
}
.chat-view.show{
  opacity: 1;
  transform: translateY(0);
  pointer-events: auto;
}

/* Header */
header{
  background: rgba(255, 255, 255, 0.92);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--line);
  position: sticky;
  top: 0;
  z-index: 30;
  box-shadow: 0 4px 20px rgba(139, 92, 246, 0.05);
}
.top{
  max-width: 1080px;
  margin: auto;
  padding: 14px 24px;
  display: flex;
  align-items: center;
  gap: 14px;
}
.brand-icon{
  width: 44px;
  height: 44px;
  display: grid;
  place-items: center;
  background-color: #f3e8ff;
  background-image: url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%20100%2080%22%20fill%3D%22none%22%3E%0A%20%20%3Cdefs%3E%0A%20%20%20%20%3ClinearGradient%20id%3D%22mHead%22%20x1%3D%2220%22%20y1%3D%2210%22%20x2%3D%2280%22%20y2%3D%2270%22%20gradientUnits%3D%22userSpaceOnUse%22%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%220%25%22%20stop-color%3D%22%23ffffff%22/%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%22100%25%22%20stop-color%3D%22%23ddd2fc%22/%3E%0A%20%20%20%20%3C/linearGradient%3E%0A%20%20%20%20%3ClinearGradient%20id%3D%22mEar%22%20x1%3D%220%22%20y1%3D%220%22%20x2%3D%221%22%20y2%3D%221%22%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%220%25%22%20stop-color%3D%22%23c4b5fd%22/%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%22100%25%22%20stop-color%3D%22%237c3aed%22/%3E%0A%20%20%20%20%3C/linearGradient%3E%0A%20%20%20%20%3ClinearGradient%20id%3D%22mScreen%22%20x1%3D%2230%22%20y1%3D%2220%22%20x2%3D%2270%22%20y2%3D%2260%22%20gradientUnits%3D%22userSpaceOnUse%22%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%220%25%22%20stop-color%3D%22%2318132d%22/%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%22100%25%22%20stop-color%3D%22%23281c47%22/%3E%0A%20%20%20%20%3C/linearGradient%3E%0A%20%20%3C/defs%3E%0A%20%20%3Crect%20x%3D%227%22%20y%3D%2224%22%20width%3D%228%22%20height%3D%2222%22%20rx%3D%224%22%20transform%3D%22rotate%28-30%2011%2035%29%22%20fill%3D%22url%28%23mEar%29%22/%3E%0A%20%20%3Crect%20x%3D%2285%22%20y%3D%2224%22%20width%3D%228%22%20height%3D%2222%22%20rx%3D%224%22%20transform%3D%22rotate%2830%2089%2035%29%22%20fill%3D%22url%28%23mEar%29%22/%3E%0A%20%20%3Crect%20x%3D%2216%22%20y%3D%2210%22%20width%3D%2268%22%20height%3D%2256%22%20rx%3D%2220%22%20fill%3D%22url%28%23mHead%29%22%20stroke%3D%22%23c4b5fd%22%20stroke-width%3D%222%22/%3E%0A%20%20%3Cpath%20d%3D%22M28%2014%20C36%2012%2064%2012%2072%2014%22%20stroke%3D%22%23ffffff%22%20stroke-width%3D%222.5%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Crect%20x%3D%2225%22%20y%3D%2218%22%20width%3D%2250%22%20height%3D%2238%22%20rx%3D%2212%22%20fill%3D%22url%28%23mScreen%29%22/%3E%0A%20%20%3Cpath%20d%3D%22M30%2024%20L28%2024%20L28%2026%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M70%2024%20L72%2024%20L72%2026%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M28%2048%20L28%2050%20L30%2050%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M72%2048%20L72%2050%20L70%2050%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M36%2039%20C36%2032%2044%2032%2044%2039%22%20stroke%3D%22%23ffffff%22%20stroke-width%3D%222.6%22%20stroke-linecap%3D%22round%22%20fill%3D%22none%22/%3E%0A%20%20%3Cpath%20d%3D%22M56%2039%20C56%2032%2064%2032%2064%2039%22%20stroke%3D%22%23ffffff%22%20stroke-width%3D%222.6%22%20stroke-linecap%3D%22round%22%20fill%3D%22none%22/%3E%0A%20%20%3Cellipse%20cx%3D%2233%22%20cy%3D%2242%22%20rx%3D%222.5%22%20ry%3D%221.5%22%20fill%3D%22%23c084fc%22%20opacity%3D%220.6%22/%3E%0A%20%20%3Cellipse%20cx%3D%2267%22%20cy%3D%2242%22%20rx%3D%222.5%22%20ry%3D%221.5%22%20fill%3D%22%23c084fc%22%20opacity%3D%220.6%22/%3E%0A%3C/svg%3E");
  background-position: center;
  background-repeat: no-repeat;
  background-size: 30px;
  color: transparent;
  border: 2px solid var(--primary);
  border-radius: 14px;
  flex-shrink: 0;
  box-shadow: 0 4px 14px rgba(91, 33, 182, 0.25);
  transition: transform 0.2s, box-shadow 0.2s;
  cursor: pointer;
}
.brand-icon:hover{
  transform: scale(1.05);
  box-shadow: 0 6px 18px rgba(139, 92, 246, 0.3);
}
h1{
  font-size: 18px;
  letter-spacing: -0.03em;
  margin: 0;
  color: var(--ink);
  font-weight: 800;
}
.subtitle{
  font-size: 12px;
  color: var(--muted-purple);
  margin: 2px 0 0;
}
.header-actions{
  margin-left: auto;
  display: flex;
  gap: 10px;
  align-items: center;
}
.profile{
  font-size: 12px;
  color: #ffffff;
  background: var(--primary);
  border: 1px solid var(--primary-dark);
  padding: 6px 14px;
  border-radius: 20px;
  max-width: 220px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 700;
  box-shadow: 0 2px 10px rgba(91, 33, 182, 0.25);
}
.profile[hidden]{display:none}
.secondary,.linkbtn{
  border: 1.5px solid var(--primary);
  background: #ffffff;
  color: var(--primary);
  padding: 8px 16px;
  border-radius: 12px;
  font-size: 13px;
  font-weight: 700;
  transition: all 0.2s;
  box-shadow: 0 2px 8px rgba(91, 33, 182, 0.08);
}
.secondary:hover{
  background: var(--primary);
  border-color: var(--primary-dark);
  color: #ffffff;
  box-shadow: 0 4px 14px rgba(91, 33, 182, 0.25);
}
.linkbtn{
  border: 0;
  background: transparent;
  color: #7c6f93;
}
.linkbtn:hover{
  background: #ede9fe;
  color: #6d28d9;
}
.primary{
  background: var(--primary-gradient);
  border: 0;
  color: white;
  padding: 12px 22px;
  border-radius: 14px;
  font-weight: 750;
  box-shadow: 0 8px 24px rgba(76, 29, 149, 0.38);
  transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
}
.primary:hover:not(:disabled){
  filter: brightness(1.08);
  transform: translateY(-2px);
  box-shadow: 0 12px 30px rgba(76, 29, 149, 0.5);
}

/* Main Chat Section */
main{
  max-width: 920px;
  width: 100%;
  margin: 0 auto;
  padding: 20px 20px 0;
  display: flex;
  flex-direction: column;
  height: calc(100dvh - 73px);
  min-height: 450px;
}
.conversation{
  flex: 1;
  overflow-y: auto;
  padding: 10px 4px 24px;
  scroll-behavior: smooth;
  display: flex;
  flex-direction: column;
  gap: 22px;
}
.conversation::-webkit-scrollbar{
  width: 6px;
}
.conversation::-webkit-scrollbar-thumb{
  background: #d8b4fe;
  border-radius: 6px;
}
.conversation::-webkit-scrollbar-track{
  background: transparent;
}

/* In-chat Welcome prompt */
.welcome{
  margin: 4vh auto 0;
  max-width: 580px;
  text-align: center;
  padding: 34px 28px;
  background: #ffffff;
  border: 1.5px solid #c4b5fd;
  border-top: 4px solid var(--primary);
  border-radius: 28px;
  box-shadow: 0 16px 40px rgba(76, 29, 149, 0.1);
  backdrop-filter: blur(10px);
  animation: fadeIn 0.4s ease-out;
}
@keyframes fadeIn{
  from{opacity: 0; transform: translateY(8px);}
  to{opacity: 1; transform: translateY(0);}
}
.welcome .brand-icon{
  margin: 0 auto 16px;
  width: 62px;
  height: 62px;
  border-radius: 18px;
  background-size: 40px;
}
.welcome h2{
  font-size: clamp(22px, 3.8vw, 28px);
  line-height: 1.25;
  letter-spacing: -0.04em;
  margin: 0 0 10px;
  color: var(--ink);
  font-weight: 800;
}
.welcome p{
  color: var(--muted);
  margin: 0;
  font-size: 14.5px;
  line-height: 1.6;
}

/* Chat messages */
.msg{
  display: flex;
  gap: 12px;
  align-items: flex-start;
  max-width: 100%;
  animation: msgIn 0.3s cubic-bezier(0.16, 1, 0.3, 1);
}
@keyframes msgIn{
  from{ opacity: 0; transform: translateY(10px); }
  to{ opacity: 1; transform: translateY(0); }
}
.msg.user{
  justify-content: flex-end;
}
.avatar{
  width: 38px;
  height: 38px;
  border-radius: 12px;
  background-color: #ede9fe;
  background-image: url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%20100%2080%22%20fill%3D%22none%22%3E%0A%20%20%3Cdefs%3E%0A%20%20%20%20%3ClinearGradient%20id%3D%22mHead%22%20x1%3D%2220%22%20y1%3D%2210%22%20x2%3D%2280%22%20y2%3D%2270%22%20gradientUnits%3D%22userSpaceOnUse%22%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%220%25%22%20stop-color%3D%22%23ffffff%22/%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%22100%25%22%20stop-color%3D%22%23ddd2fc%22/%3E%0A%20%20%20%20%3C/linearGradient%3E%0A%20%20%20%20%3ClinearGradient%20id%3D%22mEar%22%20x1%3D%220%22%20y1%3D%220%22%20x2%3D%221%22%20y2%3D%221%22%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%220%25%22%20stop-color%3D%22%23c4b5fd%22/%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%22100%25%22%20stop-color%3D%22%237c3aed%22/%3E%0A%20%20%20%20%3C/linearGradient%3E%0A%20%20%20%20%3ClinearGradient%20id%3D%22mScreen%22%20x1%3D%2230%22%20y1%3D%2220%22%20x2%3D%2270%22%20y2%3D%2260%22%20gradientUnits%3D%22userSpaceOnUse%22%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%220%25%22%20stop-color%3D%22%2318132d%22/%3E%0A%20%20%20%20%20%20%3Cstop%20offset%3D%22100%25%22%20stop-color%3D%22%23281c47%22/%3E%0A%20%20%20%20%3C/linearGradient%3E%0A%20%20%3C/defs%3E%0A%20%20%3Crect%20x%3D%227%22%20y%3D%2224%22%20width%3D%228%22%20height%3D%2222%22%20rx%3D%224%22%20transform%3D%22rotate%28-30%2011%2035%29%22%20fill%3D%22url%28%23mEar%29%22/%3E%0A%20%20%3Crect%20x%3D%2285%22%20y%3D%2224%22%20width%3D%228%22%20height%3D%2222%22%20rx%3D%224%22%20transform%3D%22rotate%2830%2089%2035%29%22%20fill%3D%22url%28%23mEar%29%22/%3E%0A%20%20%3Crect%20x%3D%2216%22%20y%3D%2210%22%20width%3D%2268%22%20height%3D%2256%22%20rx%3D%2220%22%20fill%3D%22url%28%23mHead%29%22%20stroke%3D%22%23c4b5fd%22%20stroke-width%3D%222%22/%3E%0A%20%20%3Cpath%20d%3D%22M28%2014%20C36%2012%2064%2012%2072%2014%22%20stroke%3D%22%23ffffff%22%20stroke-width%3D%222.5%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Crect%20x%3D%2225%22%20y%3D%2218%22%20width%3D%2250%22%20height%3D%2238%22%20rx%3D%2212%22%20fill%3D%22url%28%23mScreen%29%22/%3E%0A%20%20%3Cpath%20d%3D%22M30%2024%20L28%2024%20L28%2026%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M70%2024%20L72%2024%20L72%2026%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M28%2048%20L28%2050%20L30%2050%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M72%2048%20L72%2050%20L70%2050%22%20stroke%3D%22%23a78bfa%22%20stroke-width%3D%221.2%22%20stroke-linecap%3D%22round%22/%3E%0A%20%20%3Cpath%20d%3D%22M36%2039%20C36%2032%2044%2032%2044%2039%22%20stroke%3D%22%23ffffff%22%20stroke-width%3D%222.6%22%20stroke-linecap%3D%22round%22%20fill%3D%22none%22/%3E%0A%20%20%3Cpath%20d%3D%22M56%2039%20C56%2032%2064%2032%2064%2039%22%20stroke%3D%22%23ffffff%22%20stroke-width%3D%222.6%22%20stroke-linecap%3D%22round%22%20fill%3D%22none%22/%3E%0A%20%20%3Cellipse%20cx%3D%2233%22%20cy%3D%2242%22%20rx%3D%222.5%22%20ry%3D%221.5%22%20fill%3D%22%23c084fc%22%20opacity%3D%220.6%22/%3E%0A%20%20%3Cellipse%20cx%3D%2267%22%20cy%3D%2242%22%20rx%3D%222.5%22%20ry%3D%221.5%22%20fill%3D%22%23c084fc%22%20opacity%3D%220.6%22/%3E%0A%3C/svg%3E");
  background-position: center;
  background-repeat: no-repeat;
  background-size: 26px;
  color: transparent;
  flex: none;
  box-shadow: 0 3px 10px rgba(139, 92, 246, 0.15);
  border: 1px solid #d8b4fe;
}
.bubble{
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  max-width: min(740px, 100%);
  border: 1px solid #ede9fe;
  background: white;
  border-radius: 6px 20px 20px 20px;
  padding: 15px 18px;
  box-shadow: 0 4px 18px rgba(139, 92, 246, 0.05);
  font-size: 14.5px;
  line-height: 1.6;
  color: var(--ink);
}
.user .bubble{
  background: var(--user-bubble);
  border-color: transparent;
  color: #ffffff;
  border-radius: 20px 6px 20px 20px;
  box-shadow: 0 6px 22px rgba(124, 58, 237, 0.28);
  max-width: 82%;
}
.label{
  font-size: 11px;
  color: var(--muted-purple);
  font-weight: 700;
  margin-bottom: 5px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}
.user .label{
  text-align: right;
  color: #7c3aed;
}
.msg .content{
  min-width: 0;
  max-width: calc(100% - 50px);
}

/* Form card (academic profile) */
.formcard{
  margin-left: 50px;
  border: 1.5px solid #c4b5fd;
  border-top: 4px solid var(--primary);
  background: #ffffff;
  border-radius: 24px;
  padding: 26px;
  box-shadow: 0 16px 42px rgba(76, 29, 149, 0.12);
  animation: fadeIn 0.35s ease-out;
}
.formcard h3{
  margin: 0 0 6px;
  font-size: 19px;
  letter-spacing: -0.025em;
  color: var(--ink);
  font-weight: 800;
}
.formcard p{
  margin: 0 0 18px;
  color: var(--muted);
  font-size: 13.5px;
}
.fields{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px 18px;
}
.field label{
  display: block;
  font-weight: 650;
  font-size: 13px;
  margin-bottom: 6px;
  color: var(--ink);
}
.field small{
  display: block;
  color: var(--muted);
  font-size: 11px;
  margin: 4px 0;
}
.field input,.field select{
  width: 100%;
  background: #fbf9ff;
  border: 1.5px solid #c4b5fd;
  border-radius: 12px;
  padding: 11px 14px;
  color: var(--ink);
  transition: all 0.2s;
}
.field input:focus,.field select:focus{
  background: #ffffff;
  border-color: var(--primary);
  outline: 3px solid #ddd6fe;
  box-shadow: 0 0 0 3px rgba(91, 33, 182, 0.12);
}
.field [aria-invalid=true]{
  border-color: #ef4444;
}
.error{
  font-size: 12px;
  color: #dc2626;
  min-height: 0;
  display: block;
  margin-top: 4px;
}
.form-actions{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 22px;
}
.form-message{
  color: #dc2626;
  font-size: 13px;
  margin-top: 10px;
}

/* Composer Input Area */
.composer-area{
  background: transparent;
  padding: 12px 0 20px;
}
.composer{
  display: flex;
  align-items: flex-end;
  gap: 10px;
  background: white;
  border: 2px solid #c4b5fd;
  border-radius: 22px;
  padding: 8px 10px 8px 20px;
  box-shadow: 0 8px 30px rgba(91, 33, 182, 0.1);
  transition: border-color 0.2s, box-shadow 0.2s;
}
.composer:focus-within{
  border-color: var(--primary);
  box-shadow: 0 12px 36px rgba(76, 29, 149, 0.22), 0 0 0 3px rgba(91, 33, 182, 0.15);
}
.composer textarea{
  flex: 1;
  min-width: 0;
  min-height: 44px;
  max-height: 125px;
  resize: none;
  padding: 10px 0;
  border: 0;
  background: transparent;
  color: var(--ink);
  outline: none;
  font-size: 14.5px;
}
.composer textarea::placeholder{
  color: #9ca3af;
}
.composer button{
  display: flex;
  align-items: center;
  gap: 7px;
  min-height: 44px;
}
.foot{
  text-align: center;
  font-size: 11.5px;
  color: var(--muted-purple);
  padding-top: 9px;
}

/* Typing Indicator */
.typing{
  display: flex;
  gap: 6px;
  align-items: center;
  padding: 6px 4px;
}
.typing i{
  width: 7px;
  height: 7px;
  background: #a78bfa;
  border-radius: 50%;
  animation: pulse 1.2s infinite alternate;
}
.typing i:nth-child(2){animation-delay:.18s}
.typing i:nth-child(3){animation-delay:.36s}
@keyframes pulse{
  to{opacity:.25;transform:translateY(-4px)}
}

/* Results & Metrics */
.result{
  white-space: normal;
  min-width: min(390px, 100%);
}
.result strong{
  color: #5b21b6;
}
.resultgrid{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  margin: 12px 0 16px;
}
.metric{
  background: linear-gradient(135deg, #faf7ff 0%, #f3ebff 100%);
  border: 1px solid #e9dcfc;
  border-radius: 12px;
  padding: 13px 15px;
}
.metric span{
  font-size: 11px;
  display: block;
  color: var(--muted-purple);
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.4px;
}
.metric strong{
  display: block;
  font-size: 22px;
  color: var(--primary-dark);
  line-height: 1.4;
  font-weight: 850;
}
.result p{white-space:pre-wrap;margin:7px 0}
.result ul{padding-left:19px;margin:6px 0}
.result li{margin:5px 0}
.note{font-size:12px;color:var(--muted)}
.sources{
  border-top: 1px solid var(--line);
  margin-top: 14px;
  padding-top: 9px;
  font-size: 12px;
  color: var(--muted-purple);
}
.tag{
  display: inline-block;
  margin: 4px 6px 0 0;
  padding: 4px 10px;
  background: #ede9fe;
  color: var(--primary);
  border-radius: 10px;
  border: 1px solid #c4b5fd;
  font-weight: 600;
}

/* Dialog */
dialog{
  border: 1px solid var(--line);
  border-radius: 24px;
  width: min(490px, calc(100% - 30px));
  padding: 28px;
  box-shadow: 0 20px 70px rgba(76, 29, 149, 0.25);
  background: #ffffff;
}
dialog::backdrop{
  background: rgba(30, 27, 75, 0.45);
  backdrop-filter: blur(6px);
}
dialog h2{
  margin: 0 0 8px;
  font-size: 20px;
  font-weight: 800;
  color: var(--ink);
}
dialog p{
  font-size: 13px;
  color: var(--muted);
}
.hidden{display:none!important}

/* Responsive */
@media(max-width:650px){
  .top{padding:12px 16px;gap:9px;flex-wrap:wrap}
  .brand-icon{width:38px;height:38px;background-size:26px}
  h1{font-size:16px}
  .header-actions{gap:6px}
  .secondary,.linkbtn{font-size:12px;padding:7px 11px}
  .profile{max-width:130px}
  .subtitle{display:none}
  main{padding:12px 14px 0;height:calc(100dvh - 65px)}
  .welcome{margin:3vh auto 0;padding:22px 16px}
  .fields,.resultgrid{grid-template-columns:1fr}
  .formcard{margin-left:0;padding:16px}
  .conversation{gap:15px}
  .bubble{padding:13px 15px}
  .composer-area{padding-bottom:12px}
  .msg{gap:8px}
  .msg .content{max-width:calc(100% - 44px)}
}
@media(prefers-reduced-motion:reduce){
  *{scroll-behavior:auto!important;animation:none!important;transition:none!important}
}
</style>
</head>
<body>

<div id="app" class="app-shell">

  <!-- 1. WELCOME VIEW (Matches attached design) -->
  <div id="welcome-view" class="welcome-view">
    <div class="cloud-layer" aria-hidden="true">
      <div class="cloud-item c-left"><svg width="140" height="85" viewBox="0 0 140 85" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M35 70h75a20 20 0 0 0 5-39 28 28 0 0 0-52-12 24 24 0 0 0-38 23 18 18 0 0 0 10 28z" fill="url(#cGrad1)" opacity="0.9" />
  <defs>
    <linearGradient id="cGrad1" x1="20" y1="15" x2="120" y2="70" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="70%" stop-color="#f5f0ff"/>
      <stop offset="100%" stop-color="#dccdfa"/>
    </linearGradient>
  </defs>
</svg></div>
      <div class="cloud-item c-right"><svg width="180" height="100" viewBox="0 0 180 100" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M45 80h90a26 26 0 0 0 8-50 36 36 0 0 0-66-15 30 30 0 0 0-48 29 22 22 0 0 0 16 36z" fill="url(#cGrad2)" opacity="0.88" />
  <defs>
    <linearGradient id="cGrad2" x1="25" y1="20" x2="160" y2="85" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="60%" stop-color="#fbf9ff"/>
      <stop offset="100%" stop-color="#dcd0fc"/>
    </linearGradient>
  </defs>
</svg></div>
      <div class="cloud-item c-bottom"><svg width="140" height="85" viewBox="0 0 140 85" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M35 70h75a20 20 0 0 0 5-39 28 28 0 0 0-52-12 24 24 0 0 0-38 23 18 18 0 0 0 10 28z" fill="url(#cGrad1)" opacity="0.9" />
  <defs>
    <linearGradient id="cGrad1" x1="20" y1="15" x2="120" y2="70" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="70%" stop-color="#f5f0ff"/>
      <stop offset="100%" stop-color="#dccdfa"/>
    </linearGradient>
  </defs>
</svg></div>
    </div>

    <div class="hero-stage">
      <div class="floating-robot">
        <svg width="230" height="250" viewBox="0 0 220 240" fill="none" xmlns="http://www.w3.org/2000/svg" class="robot-hero-svg">
  <defs>
    <linearGradient id="headShell" x1="40" y1="20" x2="180" y2="120" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#ffffff" />
      <stop offset="60%" stop-color="#f3f0ff" />
      <stop offset="100%" stop-color="#d9cdfb" />
    </linearGradient>
    <linearGradient id="headBevel" x1="40" y1="20" x2="180" y2="120" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#ffffff" />
      <stop offset="100%" stop-color="#c4b5fd" />
    </linearGradient>
    <linearGradient id="faceScreen" x1="60" y1="36" x2="160" y2="104" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#18132d" />
      <stop offset="100%" stop-color="#281c47" />
    </linearGradient>
    <linearGradient id="bodyWhite" x1="75" y1="130" x2="145" y2="225" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#ffffff" />
      <stop offset="70%" stop-color="#f8f6ff" />
      <stop offset="100%" stop-color="#d8cefb" />
    </linearGradient>
    <linearGradient id="purpleDrip" x1="75" y1="120" x2="145" y2="185" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#bba3ff" />
      <stop offset="50%" stop-color="#9366f9" />
      <stop offset="100%" stop-color="#7c3aed" />
    </linearGradient>
    <linearGradient id="earGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#d4c5fe" />
      <stop offset="100%" stop-color="#8b5cf6" />
    </linearGradient>
    <linearGradient id="armGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ffffff" />
      <stop offset="60%" stop-color="#ede9fe" />
      <stop offset="100%" stop-color="#b89dfc" />
    </linearGradient>
    <filter id="softGlow" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="3.5" result="blur" />
      <feComposite in="SourceGraphic" in2="blur" operator="over" />
    </filter>
  </defs>

  <!-- LEFT EAR -->
  <g transform="translate(36, 68) rotate(-35)">
    <rect x="-8" y="-18" width="16" height="34" rx="8" fill="url(#earGrad)" />
    <rect x="-6" y="-15" width="12" height="10" rx="5" fill="#f5f3ff" opacity="0.85" />
    <circle cx="0" cy="5" r="5" fill="#7c3aed" />
  </g>

  <!-- RIGHT EAR -->
  <g transform="translate(184, 68) rotate(35)">
    <rect x="-8" y="-18" width="16" height="34" rx="8" fill="url(#earGrad)" />
    <rect x="-6" y="-15" width="12" height="10" rx="5" fill="#f5f3ff" opacity="0.85" />
    <circle cx="0" cy="5" r="5" fill="#7c3aed" />
  </g>

  <!-- BODY (Egg + Purple drip icing) -->
  <g id="bodyGroup">
    <ellipse cx="110" cy="176" rx="38" ry="46" fill="url(#bodyWhite)" stroke="#c4b5fd" stroke-width="1.5" />
    <path d="M73 162
             C73 140 88 128 110 128
             C132 128 147 140 147 162
             C147 172 143 175 137 170
             C133 167 129 168 127 178
             C125 186 119 188 116 179
             C114 172 108 171 105 178
             C101 187 95 184 93 172
             C91 165 85 166 82 173
             C78 178 73 174 73 162 Z" 
          fill="url(#purpleDrip)" />
    <path d="M84 137 C94 131 106 130 120 131 C128 132 133 135 135 137" 
          stroke="#ffffff" stroke-width="3" stroke-linecap="round" opacity="0.65" />
    <ellipse cx="110" cy="214" rx="20" ry="6" fill="#c4b5fd" opacity="0.35" />
  </g>

  <!-- LEFT FLOATING ARM -->
  <g transform="translate(56, 175) rotate(32)">
    <rect x="-10" y="-22" width="20" height="44" rx="10" fill="url(#armGrad)" />
    <ellipse cx="0" cy="12" rx="7" ry="6" fill="#8b5cf6" />
    <ellipse cx="-2" cy="-10" rx="4" ry="8" fill="#ffffff" opacity="0.75" />
  </g>

  <!-- RIGHT FLOATING ARM -->
  <g transform="translate(164, 175) rotate(-32)">
    <rect x="-10" y="-22" width="20" height="44" rx="10" fill="url(#armGrad)" />
    <ellipse cx="0" cy="12" rx="7" ry="6" fill="#8b5cf6" />
    <ellipse cx="2" cy="-10" rx="4" ry="8" fill="#ffffff" opacity="0.75" />
  </g>

  <!-- HEAD -->
  <g id="headGroup">
    <rect x="44" y="22" width="132" height="92" rx="34" fill="url(#headShell)" stroke="url(#headBevel)" stroke-width="2.5" />
    <path d="M68 27 C80 25 140 25 152 27" stroke="#ffffff" stroke-width="4" stroke-linecap="round" opacity="0.9" />

    <!-- Dark face screen -->
    <rect x="58" y="34" width="104" height="68" rx="22" fill="#130e29" />
    <rect x="60" y="36" width="100" height="64" rx="20" fill="url(#faceScreen)" />
    <path d="M64 48 C75 40 100 38 124 38 C140 38 152 42 156 46 C148 42 120 42 80 47 Z" fill="#ffffff" opacity="0.15" />

    <!-- Corner reticles -->
    <path d="M69 46 L66 46 L66 49" stroke="#a78bfa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.75" />
    <path d="M151 46 L154 46 L154 49" stroke="#a78bfa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.75" />
    <path d="M66 87 L66 90 L69 90" stroke="#a78bfa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.75" />
    <path d="M154 87 L154 90 L151 90" stroke="#a78bfa" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.75" />

    <!-- Curved Smiling Eyes (^  ^) -->
    <path d="M81 72 C81 59 97 59 97 72" stroke="#ffffff" stroke-width="4.5" stroke-linecap="round" fill="none" filter="url(#softGlow)" />
    <path d="M81 72 C81 59 97 59 97 72" stroke="#ffffff" stroke-width="4" stroke-linecap="round" fill="none" />
    <path d="M123 72 C123 59 139 59 139 72" stroke="#ffffff" stroke-width="4.5" stroke-linecap="round" fill="none" filter="url(#softGlow)" />
    <path d="M123 72 C123 59 139 59 139 72" stroke="#ffffff" stroke-width="4" stroke-linecap="round" fill="none" />

    <!-- Blush cheeks -->
    <ellipse cx="76" cy="78" rx="4" ry="2.2" fill="#c084fc" opacity="0.45" />
    <ellipse cx="144" cy="78" rx="4" ry="2.2" fill="#c084fc" opacity="0.45" />
  </g>
</svg>
      </div>
      <div class="robot-shadow"></div>
    </div>

    <!-- Seamless Full-Width Wave Bottom Sheet (edge-to-edge fused container) -->
    <div class="welcome-wave-container" id="welcome-sheet">
      <div class="wave-shape" aria-hidden="true">
        <svg viewBox="0 0 1440 130" fill="none" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
          <!-- Back layer wave: subtle frosted lilac depth -->
          <path d="M0,38 C320,105 560,15 820,68 C1080,115 1280,24 1440,55 L1440,130 L0,130 Z" fill="rgba(255, 255, 255, 0.48)" />
          <!-- Front solid white wave seamlessly fusing with bottom sheet -->
          <path d="M0,64 C360,122 600,28 880,76 C1120,118 1290,40 1440,64 L1440,130 L0,130 Z" fill="#ffffff" />
        </svg>
      </div>
      <div class="welcome-sheet-body">
        <div class="welcome-inner">
          <div class="welcome-badge">✦ AI Academic Assistant</div>
          <h2>Welcome to SmartConvo!</h2>
          <p class="welcome-copy">Your personal assistant for smarter academic guidance, performance predictions, and study advice.</p>
          <p id="auth-hello" hidden></p>
          <button type="button" class="linkbtn welcome-logout" id="welcome-logout" hidden>Log out</button>
          <div id="auth-box" class="auth-box">
            <div class="auth-tabs">
              <button type="button" class="auth-tab active" id="tab-login">Log in</button>
              <button type="button" class="auth-tab" id="tab-signup">Sign up</button>
            </div>
            <form id="auth-form">
              <div class="field"><label for="auth-email">Email</label><input id="auth-email" name="email" type="email" required autocomplete="username" placeholder="student@gmail.com"></div>
              <div class="field"><label for="auth-password">Password</label><input id="auth-password" name="password" type="password" required minlength="8" maxlength="128" autocomplete="current-password" placeholder="At least 8 characters"></div>
              <p id="auth-error" class="error" role="alert"></p>
              <button class="start-btn" id="auth-submit" type="submit">Log in</button>
            </form>
          </div>
          <button type="button" class="start-btn" id="start-chat-btn" hidden>
            <span>Get Started</span>
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg>
          </button>
        </div>
      </div>
    </div>
  </div>

  <!-- 2. MAIN CHAT VIEW (100% Original Elements & IDs) -->
  <div id="chat-view" class="chat-view">
    <header>
      <div class="top">
        <div class="brand-icon" id="brand-avatar" title="View Welcome" aria-hidden="true"></div>
        <div>
          <h1>Student Performance Advisor</h1>
          <p class="subtitle">Your intelligent academic assistant</p>
        </div>
        <div class="header-actions">
          <span id="profile" class="profile" hidden></span>
          <button class="secondary" id="logout" type="button" hidden>Log out</button>
          <button class="linkbtn" id="clear">Clear chat</button>
        </div>
      </div>
    </header>

    <main>
      <section id="conversation" class="conversation" role="log" aria-live="polite" aria-label="Chat conversation"></section>
      <div class="composer-area">
        <form id="composer" class="composer">
          <textarea id="question" aria-label="Your question" placeholder="Ask anything about your studies…" rows="1" maxlength="2000" required></textarea>
          <button class="primary" id="send" type="submit">
            <span>Send</span>
            <span aria-hidden="true">↑</span>
          </button>
        </form>
        <div class="foot">Academic guidance · Predictions are estimates, not guaranteed outcomes.</div>
      </div>
    </main>
  </div>

</div>

<!-- DIALOG FOR LOADING STUDENT (100% Original IDs) -->
<script>
const $=id=>document.getElementById(id), chat=$('conversation');
let profile=null,busy=false,pending=null,formCard=null;
function node(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
function scroll(){chat.scrollTop=chat.scrollHeight;}

// Smooth transition from welcome view to chat
function openChat(){
  $('welcome-view').classList.add('hide');
  $('chat-view').classList.add('show');
  setTimeout(()=>{
    $('question').focus();
    scroll();
  }, 300);
}
function showWelcomeView(){
  $('welcome-view').classList.remove('hide');
  $('chat-view').classList.remove('show');
}
$('start-chat-btn').onclick = openChat;
$('brand-avatar').onclick = showWelcomeView;

let authMode='login';
function showAccount(user){
  const loggedIn=!!user;
  $('auth-box').hidden=loggedIn;
  $('start-chat-btn').hidden=!loggedIn;
  $('auth-hello').hidden=!loggedIn;
  $('logout').hidden=!loggedIn;
  $('welcome-logout').hidden=!loggedIn;
  $('auth-hello').textContent=loggedIn?('Signed in as '+user.email):'';
  if(!loggedIn) $('auth-password').value='';
  if(loggedIn) refreshProfile();
  else updateProfile(null);
}
function setAuthMode(mode){
  authMode=mode;
  $('tab-login').classList.toggle('active', mode==='login');
  $('tab-signup').classList.toggle('active', mode==='signup');
  $('auth-submit').textContent=mode==='login'?'Log in':'Create account';
  $('auth-password').autocomplete=mode==='login'?'current-password':'new-password';
  $('auth-error').textContent='';
}
$('tab-login').onclick=()=>setAuthMode('login');
$('tab-signup').onclick=()=>setAuthMode('signup');
$('auth-form').onsubmit=async event=>{
  event.preventDefault();
  $('auth-error').textContent='';
  $('auth-submit').disabled=true;
  const body={email:$('auth-email').value.trim(), password:$('auth-password').value};
  try{
    const response=await api(authMode==='login'?'/auth/login':'/auth/signup', body);
    if(!response.ok){
      $('auth-error').textContent=response.data.error||'Could not continue.';
      return;
    }
    let user=response.data.user;
    if(authMode==='signup'){
      const login=await api('/auth/login', body);
      if(!login.ok){
        $('auth-error').textContent='Account created. Log in with the same email.';
        setAuthMode('login');
        return;
      }
      user=login.data.user;
    }
    showAccount(user);
  }catch{
    $('auth-error').textContent='The service is currently unavailable.';
  }finally{
    $('auth-submit').disabled=false;
  }
};
async function signOut(){
  try{await api('/auth/logout', {});}catch{}
  showAccount(null);
  showWelcomeView();
}
$('logout').onclick=signOut;
$('welcome-logout').onclick=signOut;

function welcome(){
  chat.replaceChildren();
  const w=node('div','welcome');
  const icon=node('div','brand-icon','✦');
  w.append(icon,node('h2','','How can I help you today?'),node('p','','Hello! I am your Student Performance Advisor. Ask me about academic performance, study materials, course prerequisites, or ways to improve.'));
  chat.append(w);
}
function add(text,role='bot'){
  // If welcome screen is still up, automatically reveal chat
  if(!$('chat-view').classList.contains('show')){
    $('welcome-view').classList.add('hide');
    $('chat-view').classList.add('show');
  }
  const w=chat.querySelector('.welcome');
  if(w)w.remove();
  const row=node('article','msg '+role), content=node('div','content'), bubble=node('div','bubble');
  if(role==='bot')row.append(node('div','avatar','SA'));
  content.append(node('div','label',role==='user'?'You':'Student Advisor'),bubble);
  if(text!==undefined)bubble.textContent=text;
  row.append(content);
  chat.append(row);
  scroll();
  return bubble;
}
function updateProfile(p){
  profile=p;
  $('profile').hidden=!p;
  $('profile').textContent=p?(p.course?('Your data · '+p.course):'Your academic data is saved'):'';
}
async function refreshProfile(){
  try{
    const r=await api('/student/session');
    updateProfile(r.ok?r.data.profile_context:null);
  }catch{
    updateProfile(null);
  }
}
async function api(path,body){
  const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  let data;
  try{data=await r.json();}catch{throw Error('The service is currently unavailable.');}
  return {ok:r.ok,status:r.status,data};
}
function lock(value){
  busy=value;
  $('send').disabled=value;
  $('clear').disabled=value;
}
function pct(x){return typeof x==='number'? (100*x).toFixed(1)+'%':'Not available';}
const labels={average_score:'Average assessment score',attendance_percentage:'Attendance',study_hours_per_week:'Weekly study hours',submitted_assignments:'Submitted assignments',missed_assignments:'Missed assignments',total_clicks:'Total platform clicks',active_days:'Active days',assessment_count:'Assessments submitted',code_module:'Module',code_presentation:'Presentation',cutoff_day:'Prediction day',vle_clicks:'Platform clicks',note:'Note'};
function formatRecords(a){
  const rows=Array.isArray(a)?a:[a];
  return rows.map(r=>Object.entries(r).filter(([k,v])=>labels[k]&&v!==null&&v!==undefined).map(([k,v])=>`${labels[k]}: ${v}${['average_score','attendance_percentage'].includes(k)?'%':''}`).join('\n')).filter(Boolean).join('\n\n')||'No matching academic records were found.';
}
function render(data){
  let a=data.answer,b=add();
  if(a&&typeof a==='object'&&!Array.isArray(a)&&a.predicted_result){
    b.classList.add('result');
    b.append(node('strong','','Your academic outlook'));
    const grid=node('div','resultgrid');
    for(const [name,val] of [['Predicted result',a.predicted_result],['Risk level',a.risk_level],['Model confidence',pct(a.confidence)],['Risk probability',pct(a.risk_probability)]]){
      const m=node('div','metric');
      m.append(node('span','',name),node('strong','',val||'Not available'));
      grid.append(m);
    }
    b.append(grid,node('p','note',`Day ${a.cutoff_day ?? '—'} · This is an ML-based estimate, not a guaranteed result. Model probabilities may be uncalibrated.`));
    if(a.note)b.append(node('p','note',a.note));
    if(data.recommendations?.length){
      b.append(node('strong','','Recommended actions'));
      const u=node('ul');
      data.recommendations.forEach(x=>u.append(node('li','',x)));
      b.append(u);
    }
    if(data.study_materials)b.append(node('p','',data.study_materials));
  }
  else if(a&&typeof a==='object'&&!Array.isArray(a)&&('prerequisites' in a||'related_courses' in a)){
    const items=a.prerequisites?a.prerequisites.map(x=>x.prerequisite):a.related_courses;
    b.textContent=(a.prerequisites?'Prerequisites for ':'Related courses for ')+a.course+':\n'+(items.length?items.map(x=>'• '+x).join('\n'):'No relationships are recorded for this course.');
  }
  else if(a&&typeof a==='object')b.textContent=formatRecords(a);
  else b.textContent=typeof a==='string'?a:'No answer was returned.';
  if(typeof data.predicted_score==='number'){
    const metric=node('div','metric');
    metric.append(node('span','','Predicted score'),node('strong','',data.predicted_score.toFixed(1)+' / 100'));
    b.prepend(metric);
  }
  if(Array.isArray(data.logs)&&data.logs.length){
    const details=node('details');
    details.append(node('summary','','Agent log ('+data.iterations+' iterations)'));
    const lines=data.logs.map(entry=>{
      const output=entry.tool_output?JSON.stringify(entry.tool_output):'';
      return 'Iteration '+entry.iteration+' · '+entry.action+(entry.tool_input?'\nInput: '+JSON.stringify(entry.tool_input):'')+(output?'\nOutput: '+output:'');
    });
    details.append(node('pre','',lines.join('\n\n')));
    b.append(details);
  }
  if(data.sources?.length){
    const s=node('div','sources','Sources');
    data.sources.forEach(x=>s.append(node('span','tag',x)));
    b.append(s);
  }
  scroll();
}
function removeForm(){if(formCard)formCard.remove();formCard=null;}
const schema=[['full_name','Full name','text',null,null,false,'Optional; used only for your profile.'],['course','Subject name (optional)','text',null,null,false,'Enter the subject you study, e.g. Mathematics or Data Science. Used for study-material suggestions, not prediction.'],['average_score','Average assessment score (%)','number',0,100,true,'Mean of graded non-exam assessments submitted by the prediction day.'],['attendance_percentage','Attendance (%)','number',0,100,false,'Optional; used for advice, not ML.'],['study_hours_per_week','Study hours per week','number',0,168,false,'Optional; used for advice, not ML.'],['submitted_assignments','Submitted assignments','number',0,1000,true,'Total non-exam submissions by the prediction day.'],['missed_assignments','Missed assignments','number',0,1000,true,'Due non-exam assessments not submitted by that day.'],['platform_activity','Learning platform activity','number',0,10000000,true,'Total clicks from course start through the prediction day.'],['previous_attempts','Previous course attempts','number',0,100,true,'Whole number of earlier attempts.']];
function showForm(cutoff){
  removeForm();
  formCard=node('form','formcard');
  formCard.noValidate=true;
  formCard.setAttribute('autocomplete','off');
  formCard.append(node('h3','','Your academic profile'),node('p','',`Please enter your actual data as of day ${cutoff} of your course. Fields marked * are required. The regression model uses the activity fields to predict a score out of 100.`));
  const fields=node('div','fields');
  for(const [key,label,type,min,max,required,hint] of schema){
    const f=node('div','field'),l=node('label','',label+(required?' *':''));
    l.htmlFor='field-'+key;
    const input=node('input');
    input.id=l.htmlFor;
    input.name=key;
    input.required=required;
    input.type=type;
    if(type==='number'){
      input.min=min;
      input.max=max;
      input.step=['average_score','attendance_percentage','study_hours_per_week'].includes(key)?'any':'1';
      input.placeholder='0';
    }else{
      input.maxLength=100;
      input.placeholder=key==='course'?'e.g. Mathematics, Data Science':'Optional';
    }
    const e=node('span','error');
    e.id='error-'+key;
    input.setAttribute('aria-describedby',e.id);
    f.append(l,input,node('small','',hint),e);
    fields.append(f);
  }
  formCard.append(fields);
  const actions=node('div','form-actions'),save=node('button','primary','Save My Data and Predict'),cancel=node('button','secondary','Cancel');
  save.type='submit';
  cancel.type='button';
  actions.append(save,cancel);
  const error=node('div','form-message');
  error.setAttribute('role','alert');
  formCard.append(actions,error);
  chat.append(formCard);
  scroll();
  cancel.onclick=()=>{
    removeForm();
    pending=null;
    add('No problem. You can keep asking general study questions.');
    $('question').focus();
  };
  formCard.onsubmit=async e=>{
    e.preventDefault();
    if(busy)return;
    const card=formCard,body=Object.fromEntries(new FormData(card));
    body.cutoff_day=cutoff;
    let invalid=false;
    for(const [key,label,type,min,max,req] of schema){
      const el=card.elements[key],val=body[key],out=card.querySelector('#error-'+key);
      let msg='';
      if(req&&!val)msg='Please complete this field.';
      else if(type==='number'&&val!==''&&(!el.validity.valid||!Number.isFinite(Number(val))))msg=`Enter a valid number between ${min} and ${max}.`;
      out.textContent=msg;
      el.setAttribute('aria-invalid',Boolean(msg));
      invalid||=Boolean(msg);
    }
    if(invalid)return;
    lock(true);
    save.disabled=cancel.disabled=true;
    error.textContent='';
    try{
      const r=await api('/student/profile',body);
      if(!r.ok){
        for(const [k,msg] of Object.entries(r.data.errors||{})){
          const el=card.elements[k];
          if(el){
            card.querySelector('#error-'+k).textContent=msg;
            el.setAttribute('aria-invalid','true');
          }
        }
        error.textContent=r.data.error||'Please check the highlighted fields.';
        return;
      }
      updateProfile(r.data.profile_context);
      removeForm();
      add('Your academic data is saved on this account. I will use it whenever you log in.');
      const q=pending||'Predict my academic performance';
      pending=null;
      lock(false);
      await send(q,false);
    }catch(e){
      error.textContent=e.message;
    }finally{
      lock(false);
      save.disabled=cancel.disabled=false;
    }
  };
}
async function send(q,showUser=true){
  q=q.trim();
  if(!q||busy)return;
  if(showUser){
    if(formCard){removeForm();pending=null;}
    add(q,'user');
    $('question').value='';
  }
  lock(true);
  const loading=add();
  const dots=node('div','typing');
  dots.setAttribute('aria-label','Thinking');
  for(let i=0;i<3;i++)dots.append(node('i'));
  loading.append(dots);
  try{
    const r=await api('/chat',{question:q});
    loading.closest('.msg').remove();
    if(!r.ok){
      add(r.data.error||'The service is currently unavailable.');
      return;
    }
    if(r.data.needs_profile){
      pending=q;
      add(r.data.answer);
      showForm(r.data.cutoff_day);
    }else render(r.data);
  }catch(e){
    loading.closest('.msg')?.remove();
    add('Could not connect to the advisor. Please try again.');
  }finally{
    lock(false);
    $('question').focus();
    scroll();
  }
}
$('composer').onsubmit=e=>{
  e.preventDefault();
  send($('question').value);
};
$('question').onkeydown=e=>{
  if(e.key==='Enter'&&!e.shiftKey){
    e.preventDefault();
    $('composer').requestSubmit();
  }
};
$('clear').onclick=async()=>{
  if(busy)return;
  pending=null;
  formCard=null;
  welcome();
  $('question').focus();
};
$('profile').title='Saved on your account and used after you log in.';
welcome();
api('/auth/me').then(r=>{if(r.ok&&r.data.user)showAccount(r.data.user);}).catch(()=>{});
</script></body></html>'''


def register_gui(app):
    @app.get('/gui')
    def gui():
        return render_template_string(PAGE)


def initialize_services(app):
    """Prepare missing indexes on startup. Log failures without blocking use of other services."""
    try:
        from rag import get_collection, ingest_documents
        if get_collection().count() == 0:
            ingest_documents()
    except Exception:
        app.logger.warning('Study material service is unavailable at startup.', exc_info=True)
    graph = None
    try:
        from graph import KnowledgeGraph
        graph = KnowledgeGraph()
        graph.initialize()
    except Exception:
        app.logger.warning('Course relationship service is unavailable at startup.', exc_info=True)
    finally:
        if graph:
            graph.close()


if __name__ == '__main__':
    load_dotenv(BASE / '.env')
    from app import app
    initialize_services(app)
    port = int(os.getenv('FLASK_PORT', '5001'))
    print(f'Open the chatbot: http://127.0.0.1:{port}/gui', flush=True)
    app.run(host='127.0.0.1', port=port, debug=False)