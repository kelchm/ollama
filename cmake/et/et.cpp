#include "et.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <executorch/extension/llm/runner/irunner.h>
#include <executorch/extension/llm/runner/llm_runner_helper.h>
#include <executorch/extension/llm/runner/stats.h>
#include <executorch/extension/llm/runner/text_llm_runner.h>
#include <executorch/runtime/core/error.h>
#include <pytorch/tokenizers/tokenizer.h>

using executorch::extension::llm::create_text_llm_runner;
using executorch::extension::llm::GenerationConfig;
using executorch::extension::llm::IRunner;
using executorch::extension::llm::load_tokenizer;
using executorch::extension::llm::Stats;
using executorch::runtime::Error;

struct et_runner {
	std::unique_ptr<IRunner> runner;
	std::unique_ptr<tokenizers::Tokenizer> tokenizer;
	int32_t context_length = 0;
	std::mutex mu;
};

static void set_error(char *err, int errlen, const std::string &msg) {
	if (err == nullptr || errlen <= 0) {
		return;
	}
	std::snprintf(err, static_cast<size_t>(errlen), "%s", msg.c_str());
}

static const char *error_name(Error err) {
	return executorch::runtime::to_string(err);
}

et_runner *et_create(const char *pte_path, const char *tokenizer_path, char *err, int errlen) {
	if (pte_path == nullptr || tokenizer_path == nullptr || pte_path[0] == '\0' || tokenizer_path[0] == '\0') {
		set_error(err, errlen, "pte path and tokenizer path are required");
		return nullptr;
	}

	auto tokenizer = load_tokenizer(tokenizer_path, nullptr, std::nullopt, 0, 0);
	if (tokenizer == nullptr) {
		set_error(err, errlen, "failed to load tokenizer");
		return nullptr;
	}

	auto encode_tokenizer = load_tokenizer(tokenizer_path, nullptr, std::nullopt, 0, 0);
	if (encode_tokenizer == nullptr) {
		set_error(err, errlen, "failed to load tokenizer");
		return nullptr;
	}

	auto runner = create_text_llm_runner(pte_path, std::move(tokenizer), std::nullopt);
	if (runner == nullptr) {
		set_error(err, errlen, "failed to create text llm runner");
		return nullptr;
	}

	auto *out = new et_runner();
	out->runner = std::move(runner);
	out->tokenizer = std::move(encode_tokenizer);
	return out;
}

int et_load(et_runner *r, char *err, int errlen) {
	if (r == nullptr || r->runner == nullptr) {
		set_error(err, errlen, "runner is nil");
		return 1;
	}
	std::lock_guard<std::mutex> lock(r->mu);
	if (r->runner->is_loaded()) {
		return 0;
	}
	Error loaded = r->runner->load();
	if (loaded != Error::Ok) {
		set_error(err, errlen, std::string("failed to load .pte: ") + error_name(loaded));
		return 1;
	}
	return 0;
}

int et_generate(et_runner *r, const char *prompt, float temperature, int32_t max_new_tokens,
		et_token_cb cb, void *user, et_stats *stats, char *err, int errlen) {
	if (r == nullptr || r->runner == nullptr) {
		set_error(err, errlen, "runner is nil");
		return 1;
	}
	if (prompt == nullptr) {
		set_error(err, errlen, "prompt is nil");
		return 1;
	}

	// Each HTTP completion is an independent request. Without reset the
	// runner keeps KV position and the next prompt is appended.
	if (r->runner->is_loaded()) {
		r->runner->reset();
	}

	GenerationConfig config;
	config.echo = false;
	config.temperature = temperature;
	config.max_new_tokens = max_new_tokens;

	et_stats last{};
	Error generated = r->runner->generate(
		prompt,
		config,
		[cb, user](const std::string &token) {
			if (cb != nullptr) {
				cb(token.c_str(), user);
			}
		},
		[&last](const Stats &s) {
			last.prompt_tokens = static_cast<int32_t>(s.num_prompt_tokens);
			last.generated_tokens = static_cast<int32_t>(s.num_generated_tokens);
			last.prompt_ms = s.prompt_eval_end_ms - s.inference_start_ms;
			last.generate_ms = s.inference_end_ms - s.prompt_eval_end_ms;
		});
	if (generated != Error::Ok) {
		set_error(err, errlen, std::string("generate failed: ") + error_name(generated));
		return 1;
	}
	if (stats != nullptr) {
		*stats = last;
		if (stats->prompt_ms < 0) {
			stats->prompt_ms = 0;
		}
		if (stats->generate_ms < 0) {
			stats->generate_ms = 0;
		}
	}
	return 0;
}

int et_tokenize(et_runner *r, const char *text, int32_t *out, int32_t outlen, char *err, int errlen) {
	if (r == nullptr || r->tokenizer == nullptr) {
		set_error(err, errlen, "runner is nil");
		return -1;
	}
	if (text == nullptr) {
		set_error(err, errlen, "text is nil");
		return -1;
	}
	auto encoded = r->tokenizer->encode(text, 0, 0);
	if (!encoded.ok()) {
		set_error(err, errlen, "tokenize failed");
		return -1;
	}
	const auto &tokens = encoded.get();
	if (out == nullptr) {
		return static_cast<int>(tokens.size());
	}
	int n = static_cast<int>(tokens.size());
	if (n > outlen) {
		n = outlen;
	}
	for (int i = 0; i < n; i++) {
		out[i] = static_cast<int32_t>(tokens[static_cast<size_t>(i)]);
	}
	return static_cast<int>(tokens.size());
}

int32_t et_context_length(et_runner *r) {
	if (r == nullptr) {
		return 0;
	}
	return r->context_length;
}

void et_stop(et_runner *r) {
	if (r == nullptr || r->runner == nullptr) {
		return;
	}
	r->runner->stop();
}

void et_destroy(et_runner *r) {
	delete r;
}
