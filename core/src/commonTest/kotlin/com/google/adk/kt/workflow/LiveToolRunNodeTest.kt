/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

@file:OptIn(ExperimentalNodeToolApi::class)

package com.google.adk.kt.workflow

import com.google.adk.kt.agents.AgentMode
import com.google.adk.kt.agents.Context
import com.google.adk.kt.agents.LiveRequestQueue
import com.google.adk.kt.agents.LlmAgent
import com.google.adk.kt.annotations.ExperimentalNodeToolApi
import com.google.adk.kt.apps.App
import com.google.adk.kt.events.Event
import com.google.adk.kt.events.EventActions
import com.google.adk.kt.models.ContentInput
import com.google.adk.kt.models.LiveConnection
import com.google.adk.kt.models.LlmRequest
import com.google.adk.kt.models.LlmResponse
import com.google.adk.kt.models.Model
import com.google.adk.kt.models.RealtimeInput
import com.google.adk.kt.runners.InMemoryRunner
import com.google.adk.kt.sessions.Session
import com.google.adk.kt.sessions.SessionKey
import com.google.adk.kt.testing.DummyLiveModel
import com.google.adk.kt.testing.DummyLiveStep
import com.google.adk.kt.testing.DummyModel
import com.google.adk.kt.testing.DummyTool
import com.google.adk.kt.testing.awaitToolResponse
import com.google.adk.kt.testing.modelFunctionCallResponse
import com.google.adk.kt.testing.modelMessage
import com.google.adk.kt.tools.BaseTool
import com.google.adk.kt.tools.NodeTool
import com.google.adk.kt.types.Blob
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.Part
import com.google.adk.kt.types.Role
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout

private const val PENDING = "The function is running asynchronously and the results are pending."

private val pendingAnswer: Map<String, Any?> = mapOf("status" to PENDING)

/** The final answer of a stream that its live session's end stopped. */
private const val STOPPED =
  "stream_child stopped streaming when its live session ended; no more updates will arrive."

/** What a live run left: the events the caller got, the stored session and the model's answers. */
private class LiveToolRun(
  val events: List<Event>,
  val session: Session,
  val answers: List<Map<String, Any?>?>,
)

/**
 * A live model that calls [toolName] once as `fc_1`, handing every answer it hears to [onAnswer].
 */
private fun callingModel(toolName: String, onAnswer: (Map<String, Any?>?) -> Unit = {}) =
  DummyLiveModel.perConnection(
    scripts =
      listOf(listOf(DummyLiveStep.Respond(modelFunctionCallResponse(toolName, id = "fc_1")))),
    onSend = { _, message ->
      for (part in (message as? ContentInput)?.content?.parts.orEmpty()) {
        part.functionResponse?.let { onAnswer(it.response) }
      }
    },
  )

/**
 * Runs, live, the root [buildRoot] makes from a model that calls [tool] once, until the model hears
 * an answer to that call that is not pending; then the caller hangs up.
 */
private fun runLiveUntilAnswered(tool: BaseTool, buildRoot: (Model) -> Node): LiveToolRun =
  runBlocking {
    val queue = LiveRequestQueue()
    val answers = mutableListOf<Map<String, Any?>?>()
    val model =
      callingModel(tool.name) { answer ->
        answers += answer
        if (answer != pendingAnswer) queue.close()
      }
    val runner = InMemoryRunner(App(appName = "live_app", rootNode = buildRoot(model)))
    val events = withTimeout(10.seconds) { runner.runLive("u", "s", queue).toList() }
    val session = checkNotNull(runner.sessionService.getSession(SessionKey("live_app", "u", "s")))
    LiveToolRun(events, session, answers)
  }

/** A streaming tool whose stream runs `child` and sends its output. */
private val streamingChildTool =
  DummyTool(name = "stream_child") { context, _ ->
    flow { emit(mapOf("result" to context.runNode(Emitter("child", "C")))) }
  }

/** A tool that runs `child` and answers with its output. */
private val childTool =
  DummyTool(name = "run_child") { context, _ ->
    mapOf("result" to context.runNode(Emitter("child", "C")))
  }

private fun liveAgent(model: Model, tool: BaseTool, mode: AgentMode? = null) =
  LlmAgent(name = "agent", model = model, tools = listOf(tool), mode = mode)

/** A workflow whose only step is a chat agent on [model], which runs live. */
private fun liveWorkflow(model: Model, tool: BaseTool) =
  Workflow(name = "wf", edges = listOf(Edge(Start, liveAgent(model, tool, AgentMode.CHAT))))

/** A node that signals once it runs, then waits until cancelled and signals that too. */
private class BlockingChild(
  val started: CompletableDeferred<Unit> = CompletableDeferred(),
  val cancelled: CompletableDeferred<Unit> = CompletableDeferred(),
) : Node {
  override val name = "blocking"

  override fun runNode(context: Context, nodeInput: Any?): Flow<Any?> = flow {
    started.complete(Unit)
    try {
      awaitCancellation()
    } finally {
      cancelled.complete(Unit)
    }
  }
}

class LiveToolRunNodeTest {
  @Test
  fun runNode_inStreamOfLiveAgentRoot_sendsTheChildsOutputAndStoresItsEvents() {
    // Act
    val run = runLiveUntilAnswered(streamingChildTool) { liveAgent(it, streamingChildTool) }

    // Assert: as in ADK Python, a live root agent's tool runs the child at the top level.
    assertEquals(listOf(pendingAnswer, mapOf("result" to "C")), run.answers)
    val child = run.events.single { it.nodeInfo?.path == "child@1" }
    assertEquals("C", child.output)
    assertTrue(run.session.events.any { it.id == child.id })
  }

  @Test
  fun runNode_inStreamOfLiveWorkflowStep_runsTheChildUnderTheStep() {
    // Act
    val run = runLiveUntilAnswered(streamingChildTool) { liveWorkflow(it, streamingChildTool) }

    // Assert
    assertEquals(listOf(pendingAnswer, mapOf("result" to "C")), run.answers)
    val child = run.events.single { it.nodeInfo?.path == "wf@1/agent@1/child@1" }
    assertEquals("C", child.output)
    assertTrue(run.session.events.any { it.id == child.id })
  }

  @Test
  fun runNode_fromToolCallOfLiveAgentRoot_storesTheChildBetweenTheCallAndItsResponse() {
    // Act
    val run = runLiveUntilAnswered(childTool) { liveAgent(it, childTool) }

    // Assert
    assertEquals(listOf<Map<String, Any?>?>(mapOf("result" to "C")), run.answers)
    val events = run.session.events
    val callIndex = events.indexOfFirst { e -> e.functionCalls().any { it.id == "fc_1" } }
    val childIndex = events.indexOfFirst { it.nodeInfo?.path == "child@1" }
    val responseIndex = events.indexOfFirst { e -> e.functionResponses().any { it.id == "fc_1" } }
    assertTrue(callIndex in 0..<childIndex, "call $callIndex, child $childIndex")
    assertTrue(childIndex < responseIndex, "child $childIndex, response $responseIndex")
  }

  @Test
  fun runNode_fromToolCallOfLiveWorkflowStep_answersWithTheChildsOutput() {
    // Act
    val run = runLiveUntilAnswered(childTool) { liveWorkflow(it, childTool) }

    // Assert
    assertEquals(listOf<Map<String, Any?>?>(mapOf("result" to "C")), run.answers)
    assertTrue(run.events.any { it.nodeInfo?.path == "wf@1/agent@1/child@1" })
  }

  @Test
  fun nodeTool_ofLiveAgentRoot_answersWithTheNodesOutput() {
    // Arrange
    val tool = NodeTool(node<Unit, String>("get_constant") { _, _ -> "constant_val" })

    // Act
    val run = runLiveUntilAnswered(tool) { liveAgent(it, tool) }

    // Assert
    assertEquals(listOf<Map<String, Any?>?>(mapOf("result" to "constant_val")), run.answers)
  }

  @Test
  fun runNode_inStreamOfLiveAgentRoot_callerHangsUpWhileTheChildRuns_cancelsTheChild(): Unit =
    runBlocking {
      // Arrange
      val child = BlockingChild()
      val tool =
        DummyTool(name = "stream_child") { context, _ ->
          flow { emit(mapOf("result" to context.runNode(child))) }
        }
      val queue = LiveRequestQueue()
      val runner =
        InMemoryRunner(
          App(appName = "live_app", rootNode = liveAgent(callingModel(tool.name), tool))
        )

      // Act
      withTimeout(10.seconds) {
        val run = async { runner.runLive("u", "s", queue).toList() }
        child.started.await()
        queue.close()
        val unused = run.await()
        // Assert: the run ended, and so did the child it was running.
        child.cancelled.await()
      }
    }

  @Test
  fun runNode_inStreamOfLiveAgentRoot_callerStopsCollecting_cancelsTheStream(): Unit = runBlocking {
    // Arrange
    val streamCancelled = CompletableDeferred<Unit>()
    val tool =
      DummyTool(name = "stream_child") { context, _ ->
        flow {
          try {
            emit(mapOf("result" to context.runNode(Emitter("child", "C"))))
            awaitCancellation()
          } finally {
            streamCancelled.complete(Unit)
          }
        }
      }
    val runner =
      InMemoryRunner(App(appName = "live_app", rootNode = liveAgent(callingModel(tool.name), tool)))

    // Act
    val child =
      withTimeout(10.seconds) {
        runner.runLive("u", "s", LiveRequestQueue()).first { it.nodeInfo?.path == "child@1" }
      }

    // Assert
    assertEquals("C", child.output)
    withTimeout(10.seconds) { streamCancelled.await() }
  }

  @Test
  fun liveAgentRoot_connectionFailsAfterPartials_slowCallerGetsEachPartialThenTheFailure(): Unit =
    runBlocking {
      // Arrange: the agent sends its partials and fails while the caller still handles the first.
      val model =
        DummyLiveModel(
          steps =
            listOf("a", "b", "c").map {
              DummyLiveStep.Respond(LlmResponse(content = modelMessage(it), partial = true))
            } + DummyLiveStep.Fail(IllegalStateException("connection dropped"))
        )
      val runner = InMemoryRunner(App(appName = "live_app", rootNode = liveAgent(model, childTool)))
      val texts = mutableListOf<String>()

      // Act
      val failure =
        assertFailsWith<IllegalStateException> {
          withTimeout(10.seconds) {
            runner.runLive("u", "s", LiveRequestQueue()).collect { event ->
              delay(200.milliseconds)
              event.content?.text()?.let { texts += it }
            }
          }
        }

      // Assert
      assertEquals("connection dropped", failure.message)
      assertEquals(listOf("a", "b", "c"), texts)
    }

  @Test
  fun runNode_fromToolCallOfLiveAgentRoot_childEventWithImage_isStoredWithItsStateDelta() {
    // Arrange: a live root agent's own media stays out of the session, but a node's does not.
    val image = Part(inlineData = Blob(mimeType = "image/png", data = ByteArray(4)))
    val drawing =
      object : Node {
        override val name = "draw"

        override fun runNode(context: Context, nodeInput: Any?): Flow<Any?> = flow {
          emit(
            Event(
              author = "",
              content = Content(role = Role.MODEL, parts = listOf(image)),
              actions = EventActions(stateDelta = mutableMapOf("drawn" to true)),
            )
          )
        }
      }
    val tool = DummyTool(name = "run_child") { context, _ -> context.runNode(drawing) ?: "drawn" }

    // Act
    val run = runLiveUntilAnswered(tool) { liveAgent(it, tool) }

    // Assert
    assertTrue(run.session.events.any { it.nodeInfo?.path == "draw@1" && it.content != null })
    assertEquals(true, run.session.state["drawn"])
  }

  @Test
  fun liveAgentRoot_connectionThrowsWhileTheCallerStops_callerGetsTheFailure(): Unit = runBlocking {
    // Arrange
    val model =
      object : Model {
        override val name = "failing-on-close"

        override fun generateContent(request: LlmRequest, stream: Boolean): Flow<LlmResponse> =
          throw UnsupportedOperationException()

        override suspend fun connect(request: LlmRequest): LiveConnection =
          object : LiveConnection {
            override suspend fun sendHistory(history: List<Content>) {}

            override suspend fun sendContent(content: Content, partial: Boolean) {}

            override suspend fun sendRealtime(input: RealtimeInput) {}

            override suspend fun closeSession() {}

            override fun receive(): Flow<LlmResponse> = flow {
              try {
                emit(LlmResponse(content = modelMessage("hello"), turnComplete = true))
                awaitCancellation()
              } finally {
                throw IllegalStateException("close failed")
              }
            }
          }
      }
    val runner = InMemoryRunner(App(appName = "live_app", rootNode = liveAgent(model, childTool)))

    // Act
    val failure =
      assertFailsWith<IllegalStateException> {
        withTimeout(10.seconds) { runner.runLive("u", "s", LiveRequestQueue()).first() }
      }

    // Assert: as when the agent runs without a node path, the failure is not lost.
    assertEquals("close failed", failure.message)
  }

  @Test
  fun runNode_inNonCancellableStreamOfLiveAgentRoot_callerStops_letsTheStreamGo(): Unit =
    runBlocking {
      // Arrange: the stream runs `child` while the caller handles the event it stops at.
      val handling = CompletableDeferred<Unit>()
      val childRan = CompletableDeferred<Unit>()
      val streamDone = CompletableDeferred<Unit>()
      val child =
        object : Node {
          override val name = "child"

          override fun runNode(context: Context, nodeInput: Any?): Flow<Any?> = flow {
            childRan.complete(Unit)
            emit("C")
          }
        }
      val tool =
        DummyTool(name = "stream_child") { context, _ ->
          flow<Any?> {
            withContext(NonCancellable) {
              handling.await()
              try {
                context.runNode(child)
              } catch (e: CancellationException) {
                // The run is gone, so its answer never comes.
              }
              streamDone.complete(Unit)
            }
          }
        }
      val model =
        DummyLiveModel(
          steps =
            listOf(
              DummyLiveStep.Respond(modelFunctionCallResponse(tool.name, id = "fc_1")),
              awaitToolResponse(),
              DummyLiveStep.Respond(
                LlmResponse(content = modelMessage("stop"), turnComplete = true)
              ),
            )
        )
      val runner = InMemoryRunner(App(appName = "live_app", rootNode = liveAgent(model, tool)))

      // Act
      withTimeout(10.seconds) {
        runner.runLive("u", "s", LiveRequestQueue()).first { event ->
          val stop = event.content?.text() == "stop"
          if (stop) {
            handling.complete(Unit)
            childRan.await()
            // Lets the child's event reach the queue the caller is about to stop reading.
            delay(50.milliseconds)
          }
          stop
        }
      }

      // Assert
      withTimeout(10.seconds) { streamDone.await() }
    }

  @Test
  fun runNode_inNonCancellableStreamOfLiveAgentRoot_callerStopsAtTheChildsEvent_letsTheStreamGo() {
    // Act
    val failure = runNonCancellableStream { events ->
      events.first { it.nodeInfo?.path == "child@1" }
    }

    // Assert
    assertNull(failure)
  }

  @Test
  fun runNode_inNonCancellableStreamOfLiveAgentRoot_callerThrowsAtTheChildsEvent_letsTheStreamGo() {
    // Act
    val failure = runNonCancellableStream { events ->
      events.collect { if (it.nodeInfo?.path == "child@1") throw IllegalArgumentException("x") }
    }

    // Assert
    assertIs<IllegalArgumentException>(failure)
  }

  @Test
  fun runNode_inNonCancellableStreamOfLiveAgentRoot_callerErrsAtTheChildsEvent_letsTheStreamGo() {
    // Act
    val failure = runNonCancellableStream { events ->
      events.collect { if (it.nodeInfo?.path == "child@1") throw AssertionError("x") }
    }

    // Assert
    assertIs<AssertionError>(failure)
  }

  @Test
  fun runNode_ofSubAgentFromToolCallOfLiveAgentRoot_runsItTurnBasedUnderTheRoot() {
    // Arrange: the sub-agent's model only answers turn-based requests.
    val helper =
      LlmAgent(
        name = "helper",
        model = DummyModel("helper") { flowOf(LlmResponse(content = modelMessage("hi"))) },
      )
    val tool =
      DummyTool(name = "run_child") { context, _ -> mapOf("result" to context.runNode(helper)) }

    // Act
    val run =
      runLiveUntilAnswered(tool) { model ->
        LlmAgent(name = "agent", model = model, tools = listOf(tool), subAgents = listOf(helper))
      }

    // Assert: as in ADK Python, a sub-agent runs under its ancestor agents.
    assertTrue(
      run.events.any { it.nodeInfo?.path == "agent@1/helper@1" && it.content?.text() == "hi" }
    )
  }

  @Test
  fun runNode_ofTaskSubAgentFromToolCallOfLiveAgentRoot_scopesItByItsNodePath() {
    // Arrange
    val helper =
      LlmAgent(
        name = "helper",
        mode = AgentMode.TASK,
        model =
          DummyModel.createSequential(
            "helper",
            listOf(modelFunctionCallResponse("finish_task", args = mapOf("result" to "done"))),
          ),
      )
    val tool =
      DummyTool(name = "run_child") { context, _ -> mapOf("result" to context.runNode(helper)) }

    // Act
    val run =
      runLiveUntilAnswered(tool) { model ->
        LlmAgent(name = "agent", model = model, tools = listOf(tool), subAgents = listOf(helper))
      }

    // Assert
    val taskEvents = run.events.filter { it.nodeInfo?.path == "agent@1/helper@1" }
    assertTrue(taskEvents.isNotEmpty())
    assertTrue(taskEvents.all { it.isolationScope == "agent@1/helper@1" })
  }

  @Test
  fun runNode_inStreamOfLiveAgentRoot_callerStopsWhileClosingTakesTime_recordsTheStreamAsStopped():
    Unit = runBlocking {
    // Arrange: closing the connection suspends, as a real one does, while the stream still waits.
    val model =
      object : Model {
        override val name = "slow-close"

        override fun generateContent(request: LlmRequest, stream: Boolean): Flow<LlmResponse> =
          throw UnsupportedOperationException()

        override suspend fun connect(request: LlmRequest): LiveConnection =
          object : LiveConnection {
            override suspend fun sendHistory(history: List<Content>) {}

            override suspend fun sendContent(content: Content, partial: Boolean) {}

            override suspend fun sendRealtime(input: RealtimeInput) {}

            override suspend fun closeSession() {
              delay(50.milliseconds)
            }

            override fun receive(): Flow<LlmResponse> = flow {
              emit(modelFunctionCallResponse(streamingChildTool.name, id = "fc_1"))
              awaitCancellation()
            }
          }
      }
    val runner =
      InMemoryRunner(App(appName = "live_app", rootNode = liveAgent(model, streamingChildTool)))

    // Act
    withTimeout(10.seconds) {
      runner.runLive("u", "s", LiveRequestQueue()).first { it.nodeInfo?.path == "child@1" }
    }

    // Assert: the stream's final answer says the session ended, not that the stream failed.
    val session = checkNotNull(runner.sessionService.getSession(SessionKey("live_app", "u", "s")))
    assertEquals(
      STOPPED,
      session.events.flatMap { it.functionResponses() }.last().response?.get("status"),
    )
  }
}

/**
 * Runs, live, a root agent whose model calls a streaming tool that runs `child` without being
 * cancellable, has [collect] collect the run, waits until the stream has finished, and returns what
 * the collection threw, if anything.
 */
private fun runNonCancellableStream(collect: suspend (Flow<Event>) -> Unit): Throwable? =
  runBlocking {
    val streamDone = CompletableDeferred<Unit>()
    val tool =
      DummyTool(name = "stream_child") { context, _ ->
        flow<Any?> {
          withContext(NonCancellable) {
            try {
              context.runNode(Emitter("child", "C"))
            } catch (e: CancellationException) {
              // The run is gone, so its answer never comes.
            }
            streamDone.complete(Unit)
          }
        }
      }
    val runner =
      InMemoryRunner(App(appName = "live_app", rootNode = liveAgent(callingModel(tool.name), tool)))
    val failure =
      try {
        withTimeout(10.seconds) { collect(runner.runLive("u", "s", LiveRequestQueue())) }
        null
      } catch (e: CancellationException) {
        throw e
      } catch (e: Throwable) {
        e
      }
    withTimeout(10.seconds) { streamDone.await() }
    failure
  }
