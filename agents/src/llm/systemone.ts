// SPDX-FileCopyrightText: 2026 LiveKit, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The System One decision wire format: TypeSafe Jev, and every provider the
 * LiveKit Inference gateway serves through `/v1/decisions`.
 */
import { z } from 'zod';
import { APIError } from '../_exceptions.js';
import {
  ChoiceResult,
  type Decision,
  type DecisionResult,
  ProbabilityResult,
  ScoreResult,
} from './decisions.js';

function object(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
}

const wireObject = z.custom<Record<string, unknown>>((value) => object(value) !== undefined);
const wireUsageCount = z.number().int().nonnegative().nullish();

const responseSchema = z.object({
  id: z.string().optional(),
  model: z.string().optional(),
  answers: wireObject,
  usage: z.object({ input_tokens: wireUsageCount, output_tokens: wireUsageCount }).optional(),
});

const answerSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('noul'), noul: z.number() }),
  z.object({
    type: z.literal('choice'),
    choice: z.string(),
    probabilities: wireObject,
    confidence: z.number().nullish(),
  }),
  z.object({
    type: z.literal('score'),
    score: z.number(),
    probabilities: wireObject,
    // TypeSafe keys the legend by level index; the gateway's OpenAI adapter sends it positionally.
    legend: z.union([z.array(z.string()), wireObject]),
    confidence: z.number().nullish(),
  }),
  // the gateway's rendering of a question the model declined
  z.object({ type: z.literal('refusal') }),
]);

/** A System One response body. `answers` are decoded separately by `decodeAnswers`. */
export interface SystemOneResponse {
  id?: string;
  model?: string;
  answers: Record<string, unknown>;
  inputTokens?: number;
  outputTokens?: number;
}

/** Parse a System One response body. Throws if the body is not valid JSON or not a response. */
export function parseResponse(text: string): SystemOneResponse {
  const { id, model, answers, usage } = responseSchema.parse(JSON.parse(text));
  return {
    id,
    model,
    answers,
    inputTokens: usage?.input_tokens ?? undefined,
    outputTokens: usage?.output_tokens ?? undefined,
  };
}

/** Encode a decision as a System One question. */
export function encodeQuestion(decision: Decision): Record<string, unknown> {
  if (decision.kind === 'probability') {
    return { type: 'noul', instructions: decision.prompt };
  }
  if (decision.kind === 'choice') {
    return { type: 'choice', instructions: decision.prompt, criteria: { ...decision.options } };
  }
  return { type: 'score', instructions: decision.prompt, criteria: [...decision.levels] };
}

function byLevelIndex(values: Record<string, unknown> | string[]): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(values).map(([key, value]) => {
      const decimal = key.trim();
      if (!/^[+-]?\d(?:_?\d)*(?:\.0+)?$/.test(decimal)) {
        throw new Error('invalid level index');
      }
      const index = Number(decimal.replaceAll('_', ''));
      if (!Number.isSafeInteger(index)) {
        throw new Error('invalid level index');
      }
      return [index, value];
    }),
  );
}

function decodeAnswer(raw: unknown): DecisionResult {
  const answer = answerSchema.parse(raw);
  if (answer.type === 'refusal') {
    throw new APIError('the model declined this decision', { retryable: false });
  }
  if (answer.type === 'noul') {
    return new ProbabilityResult({ value: answer.noul });
  }
  const providerData = { confidence: answer.confidence ?? null };
  if (answer.type === 'choice') {
    return new ChoiceResult({
      value: answer.choice,
      probabilities: answer.probabilities as Record<string, number>,
      providerData,
    });
  }
  const probabilities = byLevelIndex(answer.probabilities);
  const legend = byLevelIndex(answer.legend);
  const indices = Object.keys(probabilities);
  if (
    indices.length !== Object.keys(legend).length ||
    indices.some((key) => !Object.hasOwn(legend, key))
  ) {
    throw new APIError('score legend does not match distribution', { retryable: false });
  }
  const levels = indices
    .sort((left, right) => Number(left) - Number(right))
    .map((key) => legend[key]);
  if (!levels.every((level) => typeof level === 'string')) {
    throw new Error('invalid score legend');
  }
  return new ScoreResult({
    value: answer.score,
    probabilities: probabilities as Record<number, number>,
    levels,
    providerData,
  });
}

/** Decode a response's `answers` into results and per-decision errors. */
export function decodeAnswers(
  answers: Record<string, unknown>,
  { invalid = 'invalid decision answer' }: { invalid?: string } = {},
): [Record<string, DecisionResult>, Record<string, string>] {
  const results: Record<string, DecisionResult> = Object.create(null);
  const errors: Record<string, string> = Object.create(null);
  for (const [name, raw] of Object.entries(answers)) {
    try {
      results[name] = decodeAnswer(raw);
    } catch (error) {
      errors[name] = error instanceof APIError ? error.message : invalid;
    }
  }
  return [results, errors];
}
