// SPDX-FileCopyrightText: 2026 LiveKit, Inc.
//
// SPDX-License-Identifier: Apache-2.0
import { APIError, APIStatusError, llm } from '@livekit/agents';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DecisionModel } from './decision_model.js';

const QUESTIONS = {
  human: new llm.Probability('The caller wants a human.'),
  intent: new llm.Choice('Intent?', { booking: 'Reservation', other: 'Other' }),
  frustration: new llm.Score('Frustration?', ['Calm', 'Annoyed', 'Angry']),
};
const NO_RETRY = { maxRetry: 0, retryIntervalMs: 0, timeoutMs: 1000 };

type Body = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any

function responseBody(): Body {
  return {
    model: 'typesafe/jev-1.13.0',
    answers: {
      human: { type: 'noul', noul: 0.9 },
      intent: {
        type: 'choice',
        choice: 'booking',
        probabilities: { booking: 0.8, other: 0.2 },
        confidence: 0.5,
      },
      frustration: {
        type: 'score',
        score: 1.4,
        probabilities: { '0': 0.1, '1': 0.4, '2': 0.5 },
        legend: { '0': 'Calm', '1': 'Annoyed', '2': 'Angry' },
        confidence: 0.1,
      },
    },
    usage: { input_tokens: 50, output_tokens: 5 },
  };
}

function mockFetch(body: Body | string, status = 200) {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
    const headers = { 'x-request-id': 'request-1' };
    return typeof body === 'string'
      ? new Response(body, { status, headers })
      : Response.json(body, { status, headers });
  });
}

function modelFor(body: Body | string, status = 200) {
  const fetch = mockFetch(body, status);
  return { model: DecisionModel.withOpenRouter({ apiKey: 'test-key' }), fetch };
}

function sentBody(fetch: ReturnType<typeof mockFetch>): Body {
  return JSON.parse(fetch.mock.calls[0]![1]!.body as string);
}

describe('typesafe.DecisionModel', () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it('uses the TypeSafe API, configured model, and env key', async () => {
    vi.stubEnv('TYPESAFE_API_KEY', 'env-key');
    const fetch = mockFetch(responseBody());
    const model = new DecisionModel({ model: 'jev-1.13.0' });
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });

    const [url, init] = fetch.mock.calls[0]!;
    expect(url).toBe('https://api.typesafe.ai/v1/systemone');
    expect(new Headers(init!.headers).get('authorization')).toBe('Bearer env-key');
    expect(sentBody(fetch).model).toBe('jev-1.13.0');
    expect([model.model, model.provider]).toEqual(['jev-1.13.0', 'TypeSafe']);
    expect(response.provider).toBe('TypeSafe');
  });

  it('fails at construction without an API key', () => {
    vi.stubEnv('TYPESAFE_API_KEY', undefined);
    vi.stubEnv('OPENROUTER_API_KEY', undefined);
    expect(() => new DecisionModel()).toThrow('TYPESAFE_API_KEY');
    expect(() => DecisionModel.withOpenRouter()).toThrow('OPENROUTER_API_KEY');
  });

  it('batches all kinds and preserves distributions and usage', async () => {
    const { model, fetch } = modelFor(responseBody());
    const context = llm.ChatContext.empty();
    context.addMessage({ role: 'user', content: 'Please book a table.' });
    const collected: Parameters<llm.DecisionModelCallbacks['metrics_collected']>[0][] = [];
    model.on('metrics_collected', (m) => collected.push(m));

    const response = await model.evaluate({ input: context, decisions: QUESTIONS });

    expect(fetch).toHaveBeenCalledOnce();
    expect(fetch.mock.calls[0]![0]).toBe('https://openrouter.ai/api/alpha/decisions');
    const payload = sentBody(fetch);
    expect(payload.model).toBe('typesafe/jev-1.13');
    expect(payload.state).toBe('user: Please book a table.');
    expect(payload.questions.human.type).toBe('noul');
    expect(payload.questions.intent.criteria).toEqual(QUESTIONS.intent.options);
    expect(payload.questions.frustration.criteria).toEqual(QUESTIONS.frustration.levels);

    expect(response.results.human!.value).toBe(0.9);
    expect(response.results.intent!.value).toBe('booking');
    expect(response.results.intent!.providerData.confidence).toBe(0.5);
    const score = response.results.frustration as llm.ScoreResult;
    expect(score.kind).toBe('score');
    expect(score.value).toBe(1.4);
    expect(score.probabilities).toEqual({ 0: 0.1, 1: 0.4, 2: 0.5 });
    expect(response.requestId).toBe('request-1');
    expect(response.model).toBe('typesafe/jev-1.13.0');
    expect(response.provider).toBe('OpenRouter');
    expect(response.errors).toEqual({});
    expect(collected[0]!.inputTokens).toBe(50);
    expect(collected[0]!.metadata).toEqual({
      modelName: response.model,
      modelProvider: 'OpenRouter',
    });
  });

  it.each([
    // captured Jev response: score 1.07 with probabilities implying 1.08
    [1.07, { '0': 0.0, '1': 0.92, '2': 0.08 }],
    [1.0, { '0': 0.33, '1': 0.33, '2': 0.33 }],
    [1.4, { '0': 0.01, '1': 0.59, '2': 0.41 }],
  ])('keeps rounded score %s and its distribution', async (value, probabilities) => {
    const body = responseBody();
    Object.assign(body.answers.frustration, { score: value, probabilities });
    const { model, fetch } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });

    expect(Object.keys(response.results).sort()).toEqual(Object.keys(QUESTIONS).sort());
    const result = response.results.frustration as llm.ScoreResult;
    expect(result.value).toBe(value);
    expect(result.probabilities).toEqual(
      Object.fromEntries(Object.entries(probabilities).map(([k, p]) => [Number(k), p])),
    );
    expect(fetch).toHaveBeenCalledOnce();
  });

  it('keeps a rounded choice distribution', async () => {
    const body = responseBody();
    body.answers.intent.probabilities = { booking: 0.66, other: 0.33 };
    const { model } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });
    expect((response.results.intent as llm.ChoiceResult).probabilities).toEqual({
      booking: 0.66,
      other: 0.33,
    });
  });

  it('accepts five-level score rounding', async () => {
    // independently rounded from [0.2049 x4, 0.1804]; the reported probabilities imply 1.92
    const levels = ['Calm', 'Uneasy', 'Annoyed', 'Angry', 'Furious'];
    const questions = { ...QUESTIONS, frustration: new llm.Score('Frustration?', levels) };
    const body = responseBody();
    Object.assign(body.answers.frustration, {
      score: 1.95,
      probabilities: { '0': 0.2, '1': 0.2, '2': 0.2, '3': 0.2, '4': 0.18 },
      legend: Object.fromEntries(levels.map((level, i) => [String(i), level])),
    });
    const { model } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: questions });
    expect(response.errors).toEqual({});
    expect(response.results.frustration!.value).toBe(1.95);
  });

  it.each([
    ['missing', 'human'],
    ['wrong_kind', 'human'],
    ['unknown_label', 'intent'],
    ['out_of_range_score', 'frustration'],
    ['out_of_range_probability', 'human'],
    ['malformed', 'frustration'],
  ])('reports a %s answer without dropping the batch', async (failure, broken) => {
    const body = responseBody();
    if (failure === 'missing') delete body.answers.human;
    else if (failure === 'wrong_kind') body.answers.human = body.answers.intent;
    else if (failure === 'unknown_label') body.answers.intent.choice = 'invented';
    else if (failure === 'out_of_range_score')
      Object.assign(body.answers.frustration, {
        score: 2.01,
        probabilities: { '0': 0.0, '1': 0.0, '2': 1.0 },
      });
    else if (failure === 'out_of_range_probability') body.answers.human.noul = 1.5;
    else body.answers.frustration = { type: 'score' };

    const { model, fetch } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });

    expect(Object.keys(response.errors)).toEqual([broken]);
    expect(Object.keys(response.results).sort()).toEqual(
      Object.keys(QUESTIONS)
        .filter((name) => name !== broken)
        .sort(),
    );
    expect(response.inputTokens).toBe(50);
    expect(fetch).toHaveBeenCalledOnce();
  });

  it('reports a malformed answer with the Jev error message', async () => {
    const body = responseBody();
    body.answers.frustration = { type: 'score' };
    const { model } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });
    expect(response.errors.frustration).toBe('invalid Jev decision answer');
  });

  it('rejects the batch for an unknown answer', async () => {
    const body = responseBody();
    body.answers.unexpected = { type: 'noul', noul: 0.5 };
    const { model, fetch } = modelFor(body);
    await expect(model.evaluate({ input: '', decisions: QUESTIONS })).rejects.toBeInstanceOf(
      APIError,
    );
    expect(fetch).toHaveBeenCalledOnce();
  });

  it('does not retry auth errors', async () => {
    const { model, fetch } = modelFor({}, 401);
    const error = await model
      .evaluate({ input: '', decisions: QUESTIONS, connOptions: { ...NO_RETRY, maxRetry: 2 } })
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(APIStatusError);
    expect((error as APIStatusError).statusCode).toBe(401);
    expect(fetch).toHaveBeenCalledOnce();
  });

  it('does not retry a non-JSON success response', async () => {
    const { model, fetch } = modelFor('<html>oops</html>');
    const error = await model
      .evaluate({ input: '', decisions: QUESTIONS, connOptions: { ...NO_RETRY, maxRetry: 2 } })
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(APIError);
    expect((error as APIError).retryable).toBe(false);
    expect(fetch).toHaveBeenCalledOnce();
  });

  it('retries retryable errors per connection options', async () => {
    const { model, fetch } = modelFor({}, 503);
    await expect(
      model.evaluate({
        input: '',
        decisions: QUESTIONS,
        connOptions: { ...NO_RETRY, maxRetry: 1 },
      }),
    ).rejects.toBeInstanceOf(APIStatusError);
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it.each([
    ['missing', undefined],
    ['reversed', { '0': 'Angry', '1': 'Annoyed', '2': 'Calm' }],
  ])('rejects a %s score legend', async (_label, legend) => {
    const body = responseBody();
    if (legend === undefined) delete body.answers.frustration.legend;
    else body.answers.frustration.legend = legend;
    const { model } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });
    expect(Object.keys(response.errors)).toEqual(['frustration']);
    expect(Object.keys(response.results).sort()).toEqual(['human', 'intent']);
  });

  it('orders levels by index, not legend key order', async () => {
    const body = responseBody();
    body.answers.frustration.legend = { '2': 'Angry', '0': 'Calm', '1': 'Annoyed' };
    const { model } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });
    expect((response.results.frustration as llm.ScoreResult).levels).toEqual([
      'Calm',
      'Annoyed',
      'Angry',
    ]);
  });

  it.each([false, true])(
    'rejects a legend that shifts level indices (shift probabilities: %s)',
    async (shiftProbabilities) => {
      const body = responseBody();
      body.answers.frustration.legend = { '1': 'Calm', '2': 'Annoyed', '3': 'Angry' };
      if (shiftProbabilities) {
        body.answers.frustration.probabilities = { '1': 0.1, '2': 0.4, '3': 0.5 };
      }
      const { model } = modelFor(body);
      const response = await model.evaluate({ input: '', decisions: QUESTIONS });
      expect(Object.keys(response.errors)).toEqual(['frustration']);
    },
  );

  it('falls back to the configured model identity', async () => {
    const body = responseBody();
    delete body.model;
    const { model } = modelFor(body);
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });
    expect([response.model, response.provider]).toEqual([model.model, model.provider]);
  });

  it('reports every missing answer per decision', async () => {
    const { model } = modelFor({ answers: {} });
    const response = await model.evaluate({ input: '', decisions: QUESTIONS });
    expect(response.results).toEqual({});
    expect(Object.keys(response.errors).sort()).toEqual(Object.keys(QUESTIONS).sort());
  });

  it.each([{}, { answers: [] }, { answers: { unknown: null } }])(
    'rejects invalid batch structure %j',
    async (body) => {
      const { model } = modelFor(body);
      await expect(
        model.evaluate({ input: '', decisions: QUESTIONS, connOptions: NO_RETRY }),
      ).rejects.toBeInstanceOf(APIError);
    },
  );

  it('sends text input as-is', async () => {
    const { model, fetch } = modelFor(responseBody());
    await model.evaluate({ input: '{"ticket": "Refund please"}', decisions: QUESTIONS });
    expect(sentBody(fetch).state).toBe('{"ticket": "Refund please"}');
  });

  it('sends a conversation as a transcript without system or developer messages', async () => {
    const context = llm.ChatContext.empty();
    context.addMessage({ role: 'system', content: 'Answer only in Spanish.' });
    context.addMessage({ role: 'developer', content: 'Internal instructions.' });
    context.addMessage({ role: 'user', content: 'Book a table.' });
    context.addMessage({ role: 'assistant', content: 'I can offer', interrupted: true });
    const { model, fetch } = modelFor(responseBody());
    await model.evaluate({ input: context, decisions: QUESTIONS });
    expect(sentBody(fetch).state).toBe('user: Book a table.\nassistant: I can offer');
  });
});
