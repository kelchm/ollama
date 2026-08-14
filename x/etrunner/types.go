package etrunner

import "time"

type Stats struct {
	PromptTokens     int
	GeneratedTokens  int
	PromptDuration   time.Duration
	GenerateDuration time.Duration
}

type TokenCallback func(token string)
