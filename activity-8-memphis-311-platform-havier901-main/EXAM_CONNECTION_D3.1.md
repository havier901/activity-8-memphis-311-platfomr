# AI-102 Exam Connection: Domain 3.1 - Create Custom Agents

## The Tip

Microsoft Foundry Agent Service does in a managed way what your code does manually — routing, tool execution, and conversation memory. Understanding the manual approach here helps you evaluate when managed agents are appropriate versus when you need custom control.

## Why This Matters

### The Manual Approach (What You Built)

In Activity 8, you implemented agent routing from scratch:

1. **Manual tool definition** — You wrote JSON definitions of callable functions in `TOOL_DEFINITIONS`
2. **Manual routing logic** — You called Azure OpenAI with these tools and parsed the `tool_calls` response
3. **Manual execution** — You created the `execute_tool()` dispatcher to invoke the right pipeline
4. **Manual conversation memory** — You manually appended results to message history for multi-turn interactions

This manual approach gives you **complete control** but requires you to handle:
- Tool schema validation
- Error handling between calls
- State management across turns
- Token counting and cost tracking
- Timeout and retry logic

### The Managed Approach (Foundry Agent Service)

A managed agent service abstracts this away:
- Automatic tool schema validation
- Built-in error handling and retries
- Automatic conversation memory persistence
- Integrated observability and logging
- Guaranteed SLA and scaling

## The Exam Significance

Domain 3.1 tests whether you understand **when to choose custom agents vs managed agents**:

### Choose Custom Agents If:
- You need **fine-grained control** over tool execution order
- You have **complex conditional logic** between tools (e.g., "only call vision if photo size > 1MB")
- You need **real-time cost optimization** (don't call expensive APIs unnecessarily)
- You're building a **research prototype** where flexibility matters more than production support
- Your organization **doesn't have Foundry** available or has compliance constraints

### Choose Managed Agents (Foundry) If:
- You need **production reliability** and SLAs
- You want **automatic scaling** without managing infrastructure
- You need **built-in telemetry** and audit trails for compliance
- You're building a **long-running service** where maintenance overhead is high
- You want **Microsoft support** for agent behavior issues

## The Trade-off Analysis

| Dimension | Manual Agents | Managed Agents |
|-----------|---------------|----------------|
| **Control** | Maximum | Limited to config options |
| **Development Time** | Slower (implement error handling, memory, etc.) | Faster (use API directly) |
| **Scaling** | You manage concurrency limits and rate limiting | Service handles it automatically |
| **Debugging** | Direct access to all logic and state | Limited to logs and API responses |
| **Cost** | Transparent (you see every API call) | Bundled pricing model |
| **Compliance** | Can implement custom audit trails | Standard Microsoft audit logs |

## Exam Question Example

If you see a question like:

> "Your organization needs to build a customer support agent that routes tickets to different services. It receives 10,000 requests daily and needs 99.9% uptime. Which approach should you recommend?"

**The answer depends on the constraints:**
- If the question emphasizes **uptime/reliability** → Managed Foundry Agent Service
- If it emphasizes **custom logic** (e.g., "route based on customer tier and sentiment") → Custom agent with careful implementation

## Your Learning Path

By implementing the manual agent in Activity 8, you've learned:

1. **What agents actually do** — They're LLM-guided dispatchers that choose tools based on input semantics
2. **Why managed services exist** — Production needs reliability, scaling, and observability that manual implementations struggle to provide
3. **How to evaluate trade-offs** — You now understand the cost/benefit analysis professionals use when choosing architectures

## For the Exam

When you see Domain 3.1 questions, think in terms of:
- **Problem scope**: Is this a prototype or production?
- **Error handling needs**: How much tolerance for failures?
- **Scaling requirements**: Is this a one-off or high-volume?
- **Control requirements**: Do I need custom logic or is standard routing sufficient?

The fact that you built this manually means you can confidently explain to an interviewer why a given organization should or shouldn't use Foundry Agents — and that's exactly what the exam tests.
