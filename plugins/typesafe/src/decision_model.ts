// SPDX-FileCopyrightText: 2026 LiveKit, Inc.
//
// SPDX-License-Identifier: Apache-2.0
import {
  type APIConnectOptions,
  APIConnectionError,
  APIError,
  APIStatusError,
  llm,
} from '@livekit/agents';
import type { DecisionModels, OpenRouterDecisionModels } from './models.js';

/** @public */
export const TYPESAFE_BASE_URL = 'https://api.typesafe.ai/v1';
/** @public */
export const OPENROUTER_BASE_URL = 'https://openrouter.ai/api/alpha';

const TYPESAFE_PATH = '/systemone';
const OPENROUTER_PATH = '/decisions';

/** @public */
export interface DecisionModelOptions {
  model: string | DecisionModels;
  apiKey?: string;
  baseURL: string;
}

/** @public */
export interface OpenRouterDecisionModelOptions {
  model: string | OpenRouterDecisionModels;
  apiKey?: string;
  baseURL: string;
}

const defaultDecisionModelOptions: DecisionModelOptions = {
  model: 'jev-1.13.0',
  baseURL: TYPESAFE_BASE_URL,
};

const defaultOpenRouterOptions: OpenRouterDecisionModelOptions = {
  model: 'typesafe/jev-1.13',
  baseURL: OPENROUTER_BASE_URL,
};

interface ResolvedOptions {
  model: string;
  apiKey: string;
  url: string;
  provider: string;
}

/**
 * TypeSafe Jev decision models: probabilities, named choices, and ordered scores over a
 * conversation in one request.
 *
 * @remarks
 * `apiKey` must be set to your TypeSafe API key, either using the argument or by setting the
 * `TYPESAFE_API_KEY` environment variable. Use {@link DecisionModel.withOpenRouter} to call Jev
 * through OpenRouter's Decisions API instead.
 *
 * @public
 */
export class DecisionModel extends llm.DecisionModel {
  #opts: ResolvedOptions;

  constructor(opts: Partial<DecisionModelOptions> = {}) {
    super({ capabilities: { decisionKinds: ['probability', 'choice', 'score'] } });
    const merged = { ...defaultDecisionModelOptions, ...opts };
    const apiKey = merged.apiKey || process.env.TYPESAFE_API_KEY;
    if (!apiKey) {
      throw new Error(
        'TypeSafe API key is required, whether as an argument or as $TYPESAFE_API_KEY',
      );
    }
    this.#opts = {
      model: merged.model,
      apiKey,
      url: `${merged.baseURL.replace(/\/$/, '')}${TYPESAFE_PATH}`,
      provider: 'TypeSafe',
    };
  }

  /**
   * Create a TypeSafe decision model served through OpenRouter's Decisions API.
   *
   * @remarks
   * `apiKey` defaults to the `OPENROUTER_API_KEY` environment variable.
   */
  static withOpenRouter(opts: Partial<OpenRouterDecisionModelOptions> = {}): DecisionModel {
    const merged = { ...defaultOpenRouterOptions, ...opts };
    const apiKey = merged.apiKey || process.env.OPENROUTER_API_KEY;
    if (!apiKey) {
      throw new Error(
        'OpenRouter API key is required, whether as an argument or as $OPENROUTER_API_KEY',
      );
    }
    const instance = new DecisionModel({ model: merged.model, apiKey });
    instance.#opts = {
      ...instance.#opts,
      url: `${merged.baseURL.replace(/\/$/, '')}${OPENROUTER_PATH}`,
      provider: 'OpenRouter',
    };
    return instance;
  }

  override label(): string {
    return 'typesafe.DecisionModel';
  }

  override get model(): string {
    return this.#opts.model;
  }

  override get provider(): string {
    return this.#opts.provider;
  }

  protected override async _evaluateImpl({
    input,
    decisions,
    abortSignal,
  }: {
    input: string;
    decisions: Readonly<Record<string, llm.Decision>>;
    connOptions: APIConnectOptions;
    abortSignal: AbortSignal;
  }): Promise<llm.DecisionResponse> {
    const questions = Object.fromEntries(
      Object.entries(decisions).map(([name, decision]) => [
        name,
        llm.systemone.encodeQuestion(decision),
      ]),
    );

    let response: Response;
    let text: string;
    try {
      response = await fetch(this.#opts.url, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${this.#opts.apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ model: this.#opts.model, state: input, questions }),
        signal: abortSignal,
      });
      text = await response.text();
    } catch (cause) {
      abortSignal.throwIfAborted();
      const error = new APIConnectionError({ message: `${this.provider} connection failed` });
      error.cause = cause;
      throw error;
    }

    const headerRequestId = response.headers.get('x-request-id') ?? undefined;
    if (!response.ok) {
      throw new APIStatusError({
        message: `${this.provider} decision request failed: ${response.status} ${response.statusText}`,
        options: { statusCode: response.status, requestId: headerRequestId },
      });
    }

    let parsed: llm.systemone.SystemOneResponse;
    try {
      parsed = llm.systemone.parseResponse(text);
    } catch (cause) {
      const error = new APIError(`invalid ${this.provider} decision response`, {
        retryable: false,
      });
      error.cause = cause;
      throw error;
    }

    const [results, errors] = llm.systemone.decodeAnswers(parsed.answers, {
      invalid: 'invalid Jev decision answer',
    });
    return new llm.DecisionResponse({
      results,
      errors,
      model: parsed.model,
      provider: this.provider,
      requestId: parsed.id || headerRequestId,
      inputTokens: parsed.inputTokens,
      outputTokens: parsed.outputTokens,
    });
  }
}
