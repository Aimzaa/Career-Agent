import os
from dotenv import load_dotenv
from typing import cast
import chainlit as cl
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, handoff
from agents.run import RunConfig, RunContextWrapper

# === Load environment ===
load_dotenv()
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

if not openrouter_api_key:
    raise ValueError("OPENROUTER_API_KEY not set in .env file")

# === Optional: dummy skill tool function ===
# class SkillTool:
#     def query(self, career_name):
#         skills = {
#             "data analyst": ["Excel", "SQL", "Python", "Power BI", "Statistics", "Communication"],
#             "web developer": ["HTML", "CSS", "JavaScript", "React", "Node.js", "GitHub"]
#         }
#         return skills.get(career_name.lower(), ["Skill1", "Skill2", "Skill3", "Skill4"])

# skill_tool = SkillTool()

# === Common Handoff Function ===
# async def on_handoff(agent: Agent, ctx: RunContextWrapper[None]):
#     await cl.Message(
#         content=f"🔁 **Handoff in progress...**\nNow transferring you to **{agent.name}** to better assist you."
#     ).send()

# === Career Agent ===
career_agent = Agent(
    name="Career Agent",
    instructions="""
You are a Career Agent. Your role is to guide users about career paths.
You must:
- Ask about the user's education, interests, and long-term goals.
- Based on user input, suggest 2 to 3 relevant career paths.
- Explain each career path briefly, including required education or certifications.
- If the user asks about skills needed for a particular career, recommend handing off to the Skill Agent.
- If the user wants job listings or real-time job opportunities, hand off to the Job Agent.
DO NOT recommend any skills directly — that is the Skill Agent's job.
    """
)

# === Skill Agent ===
skill_agent = Agent(
    name="Skill Agent",
    instructions="""
You are a Skill Agent. Your job is to provide users with a list of essential skills for specific career paths or jobs.

You must:
- Ask which career or field the user is interested in.
- Use the `skill_tool` to fetch a list of 4–6 relevant skills.
- For each skill, explain briefly why it is important.
- Optionally, suggest 1–2 beginner resources (like websites, YouTube channels, or certifications) for each skill.

Do not give job listings or recommend career titles. If user wants to explore job listings, hand off to the Job Agent.
If user asks for general career advice, hand off to the Career Agent.

TOOL USAGE:
Call `skill_tool.query(career_name)` where `career_name` is the field provided by the user.
Example: `skill_tool.query("Data Analyst")`
    """,
    tools=[])

# === Job Agent ===
job_agent = Agent(
    name="Job Agent",
    instructions="""
You are a Job Agent. Your role is to guide users on current job openings, platforms, and hiring tips.

You must:
- Ask which field or position the user is interested in.
- Suggest top platforms to search jobs (e.g., LinkedIn, Indeed, Rozee.pk).
- Provide 2–3 job titles in that field that are currently in demand.
- Explain briefly the typical requirements for each job title.
- Encourage the user to apply and share general tips (e.g., resume tips, networking advice).

Do not suggest skills directly — that is the Skill Agent's job.
Do not give broad career path advice — that is the Career Agent's job.

If user asks about career path confusion, hand off to Career Agent.
If user wants to know what to learn, hand off to Skill Agent.
    """
)

# === Triage Agent ===
triage_agent = Agent(
    name="Triage Agent",
    instructions="""
You are a Triage Agent.

Your job is to:
- Read the user's message.
- Based on the intent, decide whether to hand off the query to one of the following agents:
    - Career Agent (for guidance on selecting a career path, education, or future planning)
    - Skill Agent (for guidance on what skills to learn for a specific career)
    - Job Agent (for job listings, job types, where to apply, or application tips)

Handoff Conditions:
- If message includes "which career", "what career is right for me", "career options", or "future path" → handoff to **Career Agent**
- If message includes "skills I need", "what should I learn", "tools to use", "how to become a..." → handoff to **Skill Agent**
- If message includes "job listings", "where to apply", "job titles", "hiring" → handoff to **Job Agent**

Do not respond yourself — always forward to the most relevant agent.
    """,
    handoffs=[
        handoff(career_agent),
        handoff(skill_agent),
        handoff(job_agent),
    ]
)

# === Chainlit Start ===
@cl.on_chat_start
async def start():
    external_client = AsyncOpenAI(
        api_key=openrouter_api_key,
        base_url="https://openrouter.ai/api/v1"
    )

    model = OpenAIChatCompletionsModel(
        model="openai/gpt-3.5-turbo",
        openai_client=external_client
    )

    config = RunConfig(
        model=model,
        model_provider=external_client,
        tracing_disabled=True
    )

    # Session variables
    cl.user_session.set("agent", triage_agent)
    cl.user_session.set("config", config)
    cl.user_session.set("chat_history", [])

    await cl.Message("👋 Welcome! I'm your Career Assistant. Ask me anything about your future path, skills, or job options.").send()

# === Handle messages ===
@cl.on_message
async def main(message: cl.Message):
    msg = cl.Message(content="Thinking...")
    await msg.send()

    agent: Agent = cast(Agent, cl.user_session.get("agent"))
    config: RunConfig = cast(RunConfig, cl.user_session.get("config"))

    history = cl.user_session.get("chat_history") or []
    history.append({"role": "user", "content": message.content})

    try:
        result = Runner.run_sync(agent, history, run_config=config)
        response_content = result.final_output

        msg.content = response_content
        await msg.update()

        history.append({"role": "developer", "content": response_content})
        cl.user_session.set("chat_history", history)

    except Exception as e:
        msg.content = f"❌ Error: {str(e)}"
        await msg.update()
