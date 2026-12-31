# Changelog

## [1.29.0](https://github.com/mossipcams/SaySo/compare/1.28.0...1.29.0) (2026-12-31)


### Features

* **satellite:** add Kiosk-compatible wake word arbitration ([f801060](https://github.com/mossipcams/SaySo/commit/f801060a2f820518477d3075b6d4785f94d0229e))

## [1.28.0](https://github.com/mossipcams/SaySo/compare/1.27.0...1.28.0) (2026-12-30)


### Features

* **conversation:** guard tool calls against common small-model mistakes ([12097d6](https://github.com/mossipcams/SaySo/commit/12097d65680cab2b9d778e516e4a3850c581c627))
* **satellite:** control the ReSpeaker ring lights ([eec4842](https://github.com/mossipcams/SaySo/commit/eec4842761fcca1c52a2f81611eddf63c1f2e53b))


### Bug Fixes

* **satellite:** let the wake word silence a ringing timer ([9d61bbb](https://github.com/mossipcams/SaySo/commit/9d61bbb143e0ae3dac935b7eb72c8ff35a1d4fa4))
* **satellite:** require a stop phrase to end a ringing timer ([9764f12](https://github.com/mossipcams/SaySo/commit/9764f12c452bd461a4ad01af3ca0874555bc2e4f))
* **satellite:** stop a ringing timer with a spoken stop phrase ([c8769c9](https://github.com/mossipcams/SaySo/commit/c8769c9e23917aac70430edcf5538e92019b6f87))

## [1.27.0](https://github.com/mossipcams/SaySo/compare/1.26.0...1.27.0) (2026-12-27)


### Features

* **satellite:** add conservative Koda phonics rescue ([899064d](https://github.com/mossipcams/SaySo/commit/899064d239794dc30e0451ec9c32c98797a6d075))


### Bug Fixes

* **conversation:** wait only for media actions and keep the retry limit ([85151dd](https://github.com/mossipcams/SaySo/commit/85151ddb8921d34a21fcee480fc69d398bfd3cb5))
* **ducking:** leave idle media players alone ([19f3784](https://github.com/mossipcams/SaySo/commit/19f3784bff4f73ea68491ffcaab8ac30bbb2496f))
* **evals:** run the live grounding check in the eval runner ([4c87319](https://github.com/mossipcams/SaySo/commit/4c8731998107ac1427ff7779927e3181e0328c56))
* **grounding:** allow the only device of the type the user named ([7663ad7](https://github.com/mossipcams/SaySo/commit/7663ad7eecb994ce99b7d23ca8233cb6cafc2e43))


### Documentation

* **satellite:** clarify Koda rescue bundle runbook ([e96e000](https://github.com/mossipcams/SaySo/commit/e96e000304b7891a3ff76b3045e98576bf7a26f8))

## [1.26.0](https://github.com/mossipcams/SaySo/compare/1.25.0...1.26.0) (2026-12-23)


### Features

* **ducking:** mark duck and restore calls with a tagged context ([233ecf3](https://github.com/mossipcams/SaySo/commit/233ecf3d8ccad706478d48c9b35efc7a6f72962e))
* **inference:** preload the prompt when a satellite connects ([b4569f6](https://github.com/mossipcams/SaySo/commit/b4569f6f740470639e91a38cfed9993631b655d2))
* **satellite:** flash the thinking light blue instead of red ([6410015](https://github.com/mossipcams/SaySo/commit/64100159be40ef1674d9607c0651b1c3beeec1b0))


### Bug Fixes

* **inference:** let a reconnecting satellite preload again ([6393d68](https://github.com/mossipcams/SaySo/commit/6393d683bc91d7d4438261be1c1ea3a655e1bbe5))
* **prompt:** stop the clock from forcing a full prompt re-read ([8d40c1f](https://github.com/mossipcams/SaySo/commit/8d40c1faab4ee6eca143cbe87b32f3a7ba91427a))

## [1.25.0](https://github.com/mossipcams/SaySo/compare/1.24.0...1.25.0) (2026-12-12)


### Features

* **evals:** v23 eval scope, compact_area prompt, absent-device denial ([c41c0cf](https://github.com/mossipcams/SaySo/commit/c41c0cfb62a6edff07aeaa72294dddb2fb8342e8))


### Bug Fixes

* **satellite:** upgrade linux-voice-assistant to v2.2.1 ([956865b](https://github.com/mossipcams/SaySo/commit/956865b3a2ddc1ec940a6432b20c7139139d4e34))
* **sayso:** stop VAD teardown from hanging config entry unload ([b442fcb](https://github.com/mossipcams/SaySo/commit/b442fcbc512918b342e4ccbe09f0fae7e4b92d82))

## [1.24.0](https://github.com/mossipcams/SaySo/compare/1.23.0...1.24.0) (2026-12-09)


### Features

* add compact prompt format option ([0d93691](https://github.com/mossipcams/SaySo/commit/0d936917dbafeb1cff9a85dff31100cfd3717d39))
* add homellm prompt format option ([40e48b0](https://github.com/mossipcams/SaySo/commit/40e48b03386d71f32c38f77ac3cca06b612d023c))
* **conversation:** keep listening for one retry after a failed turn ([86b6b01](https://github.com/mossipcams/SaySo/commit/86b6b013c266c74d21f0dc05f5dfac9c3d4ad2a2))
* **model:** ship SaySo LFM v20 with the compact prompt as default ([3231fed](https://github.com/mossipcams/SaySo/commit/3231fedec874a81ddc32b0b8f0e943f03bba7774))
* **prompt:** render compact prompt as the trained home-llm prompt ([d9717ae](https://github.com/mossipcams/SaySo/commit/d9717ae117655096523d17baf144efdc1a494d79))
* **satellite:** blink the mute LED while the model is thinking ([dcf8b3e](https://github.com/mossipcams/SaySo/commit/dcf8b3e51593028ba2f9328bf17439f4618d8281))
* **satellite:** send wake-word audio so Voice Support ends commands correctly ([9c46b97](https://github.com/mossipcams/SaySo/commit/9c46b97f015bcbe64c2c47caa86911ca14690ed9))
* **satellite:** softer two-note acknowledgement chime ([9c556dc](https://github.com/mossipcams/SaySo/commit/9c556dcc372c0c1d69f810ed3419f6bdc03f9178))
* **satellite:** upstream Koda check, koda_stream provider and wake LED ([68fce99](https://github.com/mossipcams/SaySo/commit/68fce9940a8503c3a413e7472b9918600f85bb17))


### Bug Fixes

* **conversation:** only treat option-only replies as answers to a pending question ([229bb59](https://github.com/mossipcams/SaySo/commit/229bb59f49a486364d8f1b00d7fcea4a09baf0f4))
* **conversation:** prune held clarifications by their expiry ([bc1b177](https://github.com/mossipcams/SaySo/commit/bc1b1772508e3dead14206eafe9e055bfc371b36))
* **conversation:** scope the retry window to the follow-up and keep unresolved clarifications ([702ca6b](https://github.com/mossipcams/SaySo/commit/702ca6b3b743112650f090122b5eb23bd3450e07))
* **conversation:** speak Volume at N for normalized volume_level ([91da47c](https://github.com/mossipcams/SaySo/commit/91da47c20391259f7eb5f8b003125d42d823fced))
* **grounding:** ground entity names on text turns too ([65f750f](https://github.com/mossipcams/SaySo/commit/65f750fa3d99f7673347af5eb14c386c38dddee5))
* **satellite:** default wake lookback to 120 ms ([365af2f](https://github.com/mossipcams/SaySo/commit/365af2f04c1e1220cd96de6a558a32e50b098eb6))
* **satellite:** make CLI wrapper executable and self-contained ([b2b323c](https://github.com/mossipcams/SaySo/commit/b2b323c2fc20b9b24851c3da104fae179cd05163))
* **satellite:** never leave the wake word suspended after a failure chime ([95c170c](https://github.com/mossipcams/SaySo/commit/95c170cf03196059c224287d39b9f3e48c2d5517))
* **satellite:** rearm the wake word if the failure chime callback is dropped ([f9755fd](https://github.com/mossipcams/SaySo/commit/f9755fd30fc39a0c1dfb4b161d9d50ff04cd7e56))
* **satellite:** send explicit audio settings on pipeline start ([438c0eb](https://github.com/mossipcams/SaySo/commit/438c0ebc4c753f3be4497bff6ddd34c60b1e8379))


### Performance Improvements

* **satellite:** skip post-playback gate on idle wakes ([f6f1c93](https://github.com/mossipcams/SaySo/commit/f6f1c93b4468fc96379895d45e348ded1a534ac9))


### Documentation

* **satellite:** record raw-audio pipeline (no gain, NS, AGC or AEC) ([73a81f5](https://github.com/mossipcams/SaySo/commit/73a81f55e7bf8dfefb5efd833631bcb463a1e112))
* **satellite:** run the PipeWire mic graph at native 16 kHz ([64a0da1](https://github.com/mossipcams/SaySo/commit/64a0da19ea602defd54f55dfe68a1cff3778de83))
* **satellite:** show AGC/NS pinned off in the STT tap chain ([5e7ad1a](https://github.com/mossipcams/SaySo/commit/5e7ad1a785430a716867bdf2bd128584c8d6af7a))

## [1.23.0](https://github.com/mossipcams/SaySo/compare/1.22.1...1.23.0) (2026-12-03)


### Features

* **grounding:** resolve entity names deterministically after the model ([3f8d4b3](https://github.com/mossipcams/SaySo/commit/3f8d4b3ab9d0c13622266b9fcb70a5258fc7d133))
* **schema:** add HassSetPosition to v2 training tool schema ([bc56439](https://github.com/mossipcams/SaySo/commit/bc56439747d26bdb8943bb693fc3b46044f10f14))

## [1.22.1](https://github.com/mossipcams/SaySo/compare/1.22.0...1.22.1) (2026-12-03)


### Bug Fixes

* **ducking:** drop MediaPlayerState.STANDBY removed in HA 2026.12 ([d250021](https://github.com/mossipcams/SaySo/commit/d250021e72e8679bda6d429c42ac6ffe455e32fe))

## [1.22.0](https://github.com/mossipcams/SaySo/compare/1.21.0...1.22.0) (2026-12-01)


### Features

* **conversation:** speak code replies after every successful action batch ([0fe589d](https://github.com/mossipcams/SaySo/commit/0fe589d5bcf739081874512e22e210b451020b0b))
* **conversation:** speak deterministic success replies on voice turns ([d3e6cb5](https://github.com/mossipcams/SaySo/commit/d3e6cb595d50e4d117928e7814330646936e4835))


### Bug Fixes

* **conversation:** coerce success reply args and skip paused timers ([758898e](https://github.com/mossipcams/SaySo/commit/758898e612058f308a0a0f5346450d6d4e8a24e3))
* **deps:** update all non-major dependencies ([7e0742e](https://github.com/mossipcams/SaySo/commit/7e0742e0db464480aafbd40d4e55cc0dce0fe5f7))

## [1.21.0](https://github.com/mossipcams/SaySo/compare/1.20.4...1.21.0) (2026-11-20)


### Features

* **evals:** add regression eval suite ([5ef9301](https://github.com/mossipcams/SaySo/commit/5ef930108d73aedfdae3ff8eed18d4c8dbc5e051))
* **integration:** ask instead of guessing on voice commands ([c0b98cb](https://github.com/mossipcams/SaySo/commit/c0b98cb674d6f46dcaf96284d20dabd714223520))


### Bug Fixes

* declare English as the only supported language ([0ad5f46](https://github.com/mossipcams/SaySo/commit/0ad5f463102208938baee473a2ba98d8d830602d))
* **evals:** correct expected tool calls and fixtures ([2f9276c](https://github.com/mossipcams/SaySo/commit/2f9276ca9b8e71dbf5f311f2dbea663ad0771513))
* **evals:** offer the HA 2026.11.1 Assist tool list per home ([7446648](https://github.com/mossipcams/SaySo/commit/744664838194b6c8be4ef2d1e6fff88b3447526e))
* **grounding:** drop unspoken areas from named-device calls ([71efc71](https://github.com/mossipcams/SaySo/commit/71efc71f5740c2c9f1c92fce9e201cfba57f3455))
* **integration:** read tool results without the deprecated attribute ([81854f6](https://github.com/mossipcams/SaySo/commit/81854f65dd0d92b251f4dcf9e888bce0029e155f))
* migrate the legacy model_path option once via async_migrate_entry ([51c7c6b](https://github.com/mossipcams/SaySo/commit/51c7c6bfc500eae78b22e4d937d66b50d0d925be))
* pin llama-cpp-python and keep its index out of the process env ([f1137f2](https://github.com/mossipcams/SaySo/commit/f1137f24943097ba7ccf615c527d3302a4a82f91))
* point the manifest at mossipcams/SaySo ([34d8fd9](https://github.com/mossipcams/SaySo/commit/34d8fd9a97ddd70add1b47bf2409380ca9c00be1))
* stop storing utterances in traces by default ([e8fa667](https://github.com/mossipcams/SaySo/commit/e8fa667fc39606174ea8953fff27b3582f469dc0))
* treat ToolResult.error as a failed action ([aac9c82](https://github.com/mossipcams/SaySo/commit/aac9c824184213b7580d429e15cf7824cc320320))


### Documentation

* **agents:** describe the 530-case promotion suite ([d5bceeb](https://github.com/mossipcams/SaySo/commit/d5bceeb2951d3514802ee1459d9febcc9acd04ee))
* **agents:** report times in 12-hour US Central ([096be1b](https://github.com/mossipcams/SaySo/commit/096be1b36518e3f11defc07b7b3c683eca087f30))
* drop plans and handoffs that sayso-training carries verbatim ([5b7626f](https://github.com/mossipcams/SaySo/commit/5b7626f52333a98e7f825b971e92156ffe71b64d))
* plan the Nov 2026 architecture review fixes ([c6fb0af](https://github.com/mossipcams/SaySo/commit/c6fb0af0098452ff16f92634a87551ba029dedbd))

## [1.20.4](https://github.com/mossipcams/SaySo/compare/1.20.3...1.20.4) (2026-11-16)


### Bug Fixes

* **deps:** update all non-major dependencies ([4b38b03](https://github.com/mossipcams/SaySo/commit/4b38b03494beb1bea4e8d0123a584165cbd50ee0))
* **integration:** say why a Home Assistant target match failed ([b5e20f6](https://github.com/mossipcams/SaySo/commit/b5e20f6bf5973f2acbfcd7791d272841439e33bb))
* **integration:** say why a voice command failed ([48e5624](https://github.com/mossipcams/SaySo/commit/48e5624c7104a630164db243c374c164784892d9))

## [1.20.3](https://github.com/mossipcams/SaySo/compare/1.20.2...1.20.3) (2026-11-12)


### Bug Fixes

* **deps:** update dependency livekit-wakeword to v2 ([8888dd7](https://github.com/mossipcams/SaySo/commit/8888dd79e6902dc1590834384c5d159c15ff1b9a))
* **evals:** grade clarifications by their candidates and accept redundant domains ([41efaec](https://github.com/mossipcams/SaySo/commit/41efaec191d1ce009a312e3e41bc5edc8d81c344))
* **integration:** execute tools with the model's original arguments ([dfd761f](https://github.com/mossipcams/SaySo/commit/dfd761fa3d61802458f8b624a90e6e09bdad6073))
* **integration:** execute tools with the model's original arguments ([ce8c119](https://github.com/mossipcams/SaySo/commit/ce8c119bb0bd0f6846a39ba5a53fec664b59b8ed))
* **integration:** harden media ducking restores ([b59f649](https://github.com/mossipcams/SaySo/commit/b59f649e294d0ef29eb0fcd575c87e28b5928a11))
* **integration:** make volume intents wait for ducking restores ([ca660de](https://github.com/mossipcams/SaySo/commit/ca660de7377b840935dd94e49f024fe9b8d31bee))
* **wake:** score every wake window on the Pi satellite ([8ddd013](https://github.com/mossipcams/SaySo/commit/8ddd013698064462dd6abfc695274e125e0ee646))

## [1.20.2](https://github.com/mossipcams/SaySo/compare/1.20.1...1.20.2) (2026-11-06)


### Bug Fixes

* **integration:** send earlier turns to the model only after a clarifying question ([5d6a1de](https://github.com/mossipcams/SaySo/commit/5d6a1dea16d5940adf9e722dd2230d2dec6ab4b4))

## [1.20.1](https://github.com/mossipcams/SaySo/compare/1.20.0...1.20.1) (2026-11-06)


### Bug Fixes

* **integration:** mute non-playing TVs instead of restoring stale volume ([a139728](https://github.com/mossipcams/SaySo/commit/a139728e244e8111bd9182dd69a1c65972c19579))

## [1.20.0](https://github.com/mossipcams/SaySo/compare/1.19.0...1.20.0) (2026-11-05)


### Features

* **integration:** duck media players while a satellite listens ([a7e4ce2](https://github.com/mossipcams/SaySo/commit/a7e4ce2d1e24322aed0626786b6217e49e710067))
* **wake:** livekit-wakeword v2 on local Piper + v10u/v10v/eval tools ([d7e4d06](https://github.com/mossipcams/SaySo/commit/d7e4d06e230921a7ee2efe5919d04ff083b2b854))
* **wake:** synthetic voices over TV for Koda TV-on wakes (v10t) ([b1ebc9a](https://github.com/mossipcams/SaySo/commit/b1ebc9a3f3c398b7e3c4ca7b8af81930a409d3ed))


### Bug Fixes

* **integration:** keep SaySo loading when the volume-step override fails to import ([189c971](https://github.com/mossipcams/SaySo/commit/189c9713bcf35f4cd8cf2efc0429cce82fcfd40d))


### Documentation

* **wake:** round 3 results, deploy v10u ensemble ([3701c7c](https://github.com/mossipcams/SaySo/commit/3701c7c254cf7026c8c96921478b8243714a883a))

## [1.19.0](https://github.com/mossipcams/SaySo/compare/1.18.0...1.19.0) (2026-11-04)


### Features

* **wake:** add the TV-on logit ensemble builder, staging and real-TV eval ([213b7fe](https://github.com/mossipcams/SaySo/commit/213b7fe65b20a4efd1c4dfb750f5b8c8b039c18f))


### Bug Fixes

* **integration:** step the volume of players without VOLUME_SET ([9e65737](https://github.com/mossipcams/SaySo/commit/9e657374ec7df0d5ddd37b14e238b887719f37a3))
* **integration:** step the volume of players without VOLUME_SET ([e7aaf93](https://github.com/mossipcams/SaySo/commit/e7aaf93d4117315cc3e7289b069cd6052c903186))


### Documentation

* **wake:** fix duplicated line in the TV-on README section ([aaae6ba](https://github.com/mossipcams/SaySo/commit/aaae6bac5f3db0e4263631f9e5a08c050ebc14e8))
* **wake:** plan the TV-on logit ensemble (v9b + v10k + v10l) ([008b859](https://github.com/mossipcams/SaySo/commit/008b85956ebb6e7cbcedc91231d4ac0f6e826d9c))

## [1.18.0](https://github.com/mossipcams/SaySo/compare/1.17.1...1.18.0) (2026-11-03)


### Features

* **satellite:** restore wake miss-capture (detection pre/post context, score trace) ([659441e](https://github.com/mossipcams/SaySo/commit/659441ef7515f41c8b47a347fae05f373952a749))


### Bug Fixes

* **evals:** prompt the model with the embedded runtime tool layout ([d531eaa](https://github.com/mossipcams/SaySo/commit/d531eaaafa26d08c641d1729ffa4c97121bbe712))
* **integration:** inline the tool list in the key order the model trained on ([b5f615f](https://github.com/mossipcams/SaySo/commit/b5f615f8a8f0902467772d7f159fc62d7be29845))
* **satellite:** detect the wake word every 80 ms and widen the lookback to 220 ms ([2cfabdb](https://github.com/mossipcams/SaySo/commit/2cfabdb30476f9cf23883fb92505bc73d6098cb2))
* **satellite:** miner follows the detection provider hop ([fa524db](https://github.com/mossipcams/SaySo/commit/fa524db62f00aece8ae3baaecbeef5eaa6808b29))

## [1.17.1](https://github.com/mossipcams/SaySo/compare/1.17.0...1.17.1) (2026-11-02)


### Bug Fixes

* **integration:** evict the least recently used prompt checkpoint ([39a7533](https://github.com/mossipcams/SaySo/commit/39a7533155a61b7226718cde38f5ad4772e65039))

## [1.17.0](https://github.com/mossipcams/SaySo/compare/1.16.3...1.17.0) (2026-11-02)


### Features

* **integration:** reuse the cached prompt across embedded voice commands ([382623c](https://github.com/mossipcams/SaySo/commit/382623c320569b91edcb468a4f0adc64910eb666))


### Bug Fixes

* **deps:** update all non-major dependencies ([#165](https://github.com/mossipcams/SaySo/issues/165)) ([b62bb4a](https://github.com/mossipcams/SaySo/commit/b62bb4a91ab60c0aba411247b343e0b9792b9e28))


### Documentation

* **satellite:** document the Pi deploy and safe uv sync ([e842d00](https://github.com/mossipcams/SaySo/commit/e842d00ddb12012ab4ce3256fb14bd4cf4fd0ab8))

## [1.16.3](https://github.com/mossipcams/SaySo/compare/1.16.2...1.16.3) (2026-10-30)


### Bug Fixes

* **satellite:** upgrade linux-voice-assistant to v1.1.18 ([9843212](https://github.com/mossipcams/SaySo/commit/9843212d2b4de34adb1ea3e01dd63cd82e97a6cb))

## [1.16.2](https://github.com/mossipcams/SaySo/compare/1.16.1...1.16.2) (2026-10-28)


### Bug Fixes

* **evals:** accept alias and script-equivalent calls; fix contradictory cases ([c7703c5](https://github.com/mossipcams/SaySo/commit/c7703c547cf24bfb43e60785a4570c5f5bd7ca2e))
* **integration:** accept Any-wrapped required slot names ([0734a6a](https://github.com/mossipcams/SaySo/commit/0734a6a31b5de47cef3b5889f74f1ea82b80867e))
* **integration:** keep domain contract detection unchanged ([f74f3a0](https://github.com/mossipcams/SaySo/commit/f74f3a0c0b982be3c87bd1a5f18f982a39de84d6))

## [1.16.1](https://github.com/mossipcams/SaySo/compare/1.16.0...1.16.1) (2026-10-26)


### Bug Fixes

* **integration:** use one model control for embedded entries ([b8c2b20](https://github.com/mossipcams/SaySo/commit/b8c2b209fdf45c56727b1080605fbe506457e533))

## [1.16.0](https://github.com/mossipcams/SaySo/compare/1.15.1...1.16.0) (2026-10-26)


### Features

* **integration:** let embedded users choose the SaySo model ([4389d7b](https://github.com/mossipcams/SaySo/commit/4389d7b601ca6c2fe1fbae68e5cbb19261ea1cfb))

## [1.15.1](https://github.com/mossipcams/SaySo/compare/1.15.0...1.15.1) (2026-10-26)


### Bug Fixes

* **integration:** sync stored model option to the shipped default ([47307e1](https://github.com/mossipcams/SaySo/commit/47307e1aef1141306b78fade10e40c72512d75df))

## [1.15.0](https://github.com/mossipcams/SaySo/compare/1.14.0...1.15.0) (2026-10-26)


### Features

* **model:** publish SaySo LFM v11 as the integration default (manual override) ([46c6af2](https://github.com/mossipcams/SaySo/commit/46c6af2cf1d58ca055060c5f8a8cae0c54497498))
* **wake:** evict oldest mining records when the spool is full ([f0786be](https://github.com/mossipcams/SaySo/commit/f0786befebbdb6feb93b4bcdcef203c1ffa9a222))

## [1.14.0](https://github.com/mossipcams/SaySo/compare/1.13.0...1.14.0) (2026-10-19)


### Features

* **evals:** gate on Home Assistant context look-alikes ([4b525f0](https://github.com/mossipcams/SaySo/commit/4b525f06be8de97a6b8d3d9242a9cb32e0a0042d))
* **evals:** gate on Home Assistant context look-alikes ([df49822](https://github.com/mossipcams/SaySo/commit/df49822df225a0db6ae2300d627e3c101fd9b15f))
* **evals:** match the production prompt and gate on real failing commands ([99fa376](https://github.com/mossipcams/SaySo/commit/99fa376c337ea9035b1f4c9f8ab1e2a1d8d7d46c))
* **model:** publish SaySo LFM v7 as the integration default ([6eac91f](https://github.com/mossipcams/SaySo/commit/6eac91f6b0cb2d973b99f366ea02b4ac1264e76c))
* **satellite:** capture raw pre-gain context and processing state in wake mining ([78d55aa](https://github.com/mossipcams/SaySo/commit/78d55aaee0045d88c7938708fcd9bae725f520e2))
* **wake:** default dma_kws_threshold to 0.90 (22/27 real wakes) and document the trade-off ([61fa70b](https://github.com/mossipcams/SaySo/commit/61fa70baf9b04ce528ec03716035cef5ba52eb47))
* **wake:** log the verifier score on every wake that passes ([0333195](https://github.com/mossipcams/SaySo/commit/0333195fc93fca4efb0bdd8f3a031c1f06429dea))
* **wake:** optional Moonshine second stage; don't lock out after a veto ([8c871fc](https://github.com/mossipcams/SaySo/commit/8c871fc3db3f1ad98c5e8f50232a638f75605b33))
* **wake:** replace Moonshine with DMA-KWS Stage II as the second stage ([10b5b82](https://github.com/mossipcams/SaySo/commit/10b5b8242cb63633f5f603736232483ba27f2203))
* **wake:** train Koda with stock LiveKit steps; retire Atlas files ([14de4d4](https://github.com/mossipcams/SaySo/commit/14de4d4d573a66fb0b059d68f4b87e4d0e1727ca))


### Bug Fixes

* **deps:** update all non-major dependencies ([#124](https://github.com/mossipcams/SaySo/issues/124)) ([18bdae2](https://github.com/mossipcams/SaySo/commit/18bdae29b4c680938f457882f0dc6476c6082c75))
* **deps:** update all non-major dependencies ([#133](https://github.com/mossipcams/SaySo/issues/133)) ([ff9889d](https://github.com/mossipcams/SaySo/commit/ff9889d6f4a9495f4072d254c57bddabcb017b93))
* **evals:** accept a scalar GetLiveContext domain ([1d0eb5a](https://github.com/mossipcams/SaySo/commit/1d0eb5aacf7274e3e4b192e70fd98fe60fb154ea))
* **satellite:** address PR 132 review notes ([58e89fa](https://github.com/mossipcams/SaySo/commit/58e89fa7c8375f186c42d5d8ad37047c93151ac5))
* **satellite:** commit missing ingest_record module for wake mining ([ecaf676](https://github.com/mossipcams/SaySo/commit/ecaf6767bcfb1acd28cbfa8ef1c2fe3fa1c6f06c))
* **wake:** pin and verify the Moonshine model; never download at runtime ([0e4d03f](https://github.com/mossipcams/SaySo/commit/0e4d03f2345cd6c1303f88d2f44524852df3cd0d))
* **wake:** review fixes for the DMA-KWS verifier ([bc671df](https://github.com/mossipcams/SaySo/commit/bc671df44f33ac590e285d168fbb182a9278881b))


### Documentation

* **agents:** local agent runs the full delegation loop ([9f91300](https://github.com/mossipcams/SaySo/commit/9f913005693e2e055d7c5ad11e168b9b8ef8f444))
* **agents:** remove training notes from AGENTS.md ([5390dad](https://github.com/mossipcams/SaySo/commit/5390dad610c40e540f2190bd667c28f503b87ee7))

## [1.13.0](https://github.com/mossipcams/SaySo/compare/1.12.0...1.13.0) (2026-10-02)


### Features

* **gpu:** serve Qwen during generation, hold GPU for training ([403a054](https://github.com/mossipcams/SaySo/commit/403a054463de950b5b0e0e5b9b479dc468a00fcc))
* **sayso:** expose satellite VAD endpointing sensitivity ([31d130f](https://github.com/mossipcams/SaySo/commit/31d130fc0402dcd8ebea3efd36c7cdd4162ea7fa))
* **training:** v6 generator fixes for v5b eval failure modes ([d0f35d2](https://github.com/mossipcams/SaySo/commit/d0f35d24a609645fa579aa6836151b64901141f8))
* **wake:** switch wake word to Atlas; retire SaySo wake data ([5d20919](https://github.com/mossipcams/SaySo/commit/5d2091912f331461a1133ff050c84763504bdb7f))


### Bug Fixes

* **satellite:** advance HA VAD with silence pre-roll ([526c6a2](https://github.com/mossipcams/SaySo/commit/526c6a230eb5482beb11be838a36ced286f77f8e))
* **satellite:** warm up HA VAD before command audio ([cd833f8](https://github.com/mossipcams/SaySo/commit/cd833f80e0c547cf797823cdc386839a3d133ded))


### Performance Improvements

* **satellite:** flush wake ring immediately after VAD primer ([c0cd6ec](https://github.com/mossipcams/SaySo/commit/c0cd6ec9a61825ed8f2156f348f48c7047b0be55))


### Documentation

* **wake:** reserve GPU only for training ([60864c7](https://github.com/mossipcams/SaySo/commit/60864c767755991f1e9b1c34da0803a4ca195377))

## [1.12.0](https://github.com/mossipcams/SaySo/compare/1.11.0...1.12.0) (2026-09-25)


### Features

* **model:** set v5b champion as default weights ([5c47c3b](https://github.com/mossipcams/SaySo/commit/5c47c3b9555c440d83cec2762392f339fbc34372))

## [1.11.0](https://github.com/mossipcams/SaySo/compare/1.10.0...1.11.0) (2026-09-25)


### Features

* **training:** allow audited model promotion override ([37171ca](https://github.com/mossipcams/SaySo/commit/37171ca2dffa0f86b74e42143b44d37403ccc04c))


### Documentation

* **training:** designate SaySo v5b champion ([20cf165](https://github.com/mossipcams/SaySo/commit/20cf165d6950cd3c0ef5dce769d99b020910882a))

## [1.10.0](https://github.com/mossipcams/SaySo/compare/1.9.0...1.10.0) (2026-09-25)


### Features

* **training:** gate full runs on local promotion ([298e3cf](https://github.com/mossipcams/SaySo/commit/298e3cf52e1195af71c75bfe3bee90c2c4258a4c))
* **training:** per-pipeline VM layout with one GPU lock ([cc38014](https://github.com/mossipcams/SaySo/commit/cc3801417a54106ca2636ded9b7b8ec9bbdf6dbb))
* **training:** v5 full-SFT corpus generator and LLaMA-Factory view ([7c4690a](https://github.com/mossipcams/SaySo/commit/7c4690a4934ed71396b4fb0ac4fa4bb631263aad))
* **wake:** ship recorded sessions to the train VM corpus ([a900f76](https://github.com/mossipcams/SaySo/commit/a900f764b4568816f20bad494505deda38757771))


### Documentation

* drop planning files from PR ([8db4b3c](https://github.com/mossipcams/SaySo/commit/8db4b3c51d0e4c05a63174e10256d2ff8d533a56))
* exclude planning notes from PR ([438d24a](https://github.com/mossipcams/SaySo/commit/438d24ad50607a9c8484f471bc77873d8cb8cb3f))
* remove retired trainer references ([9a9b08c](https://github.com/mossipcams/SaySo/commit/9a9b08cdb2c368a76b368deddc319773195499e7))
* **training:** clarify historical corpus notes ([e287f3f](https://github.com/mossipcams/SaySo/commit/e287f3f1a02d0278ad3de95bc71e526affeb4166))
* **training:** consolidate lifecycle guidance ([cdf136d](https://github.com/mossipcams/SaySo/commit/cdf136d1b46d1dd777655c1d03d8add1bf12e974))
* **training:** split the training plan into LFM and wake-word plans ([9793ff8](https://github.com/mossipcams/SaySo/commit/9793ff871609892934c48bdd6dfff6c651c92c75))

## [1.9.0](https://github.com/mossipcams/SaySo/compare/1.8.0...1.9.0) (2026-09-22)


### Features

* **wake:** lock LiveKit generate-first training and skip legacy mel verifier ([127e341](https://github.com/mossipcams/SaySo/commit/127e341e58d0dc44b794376c61adac14989c5cd2))

## [1.8.0](https://github.com/mossipcams/SaySo/compare/1.7.0...1.8.0) (2026-09-21)


### Features

* **wake:** add long-form corpus pipeline for wake training ([94d2f81](https://github.com/mossipcams/SaySo/commit/94d2f816a786495c1c578be1815502760d3c314e))
* **wake:** rsync long-form sessions to the train VM then delete on Pi ([6cb3828](https://github.com/mossipcams/SaySo/commit/6cb3828995d09b7c41ebfc69a942ebd33973d412))

## [1.7.0](https://github.com/mossipcams/SaySo/compare/1.6.1...1.7.0) (2026-09-21)


### Features

* **satellite:** add wake mining pipeline, strict eval, and wake_train stub ([fb95621](https://github.com/mossipcams/SaySo/commit/fb95621fb791b00da20d34b3223ae70936ae1ab0))
* **satellite:** drop NanoWakeWord after live false wakes ([75ddae3](https://github.com/mossipcams/SaySo/commit/75ddae3d71fdaae29d1b84387dc2b1bb0256f00e))
* **satellite:** promote ACAV NanoWakeWord SaySo model ([105101a](https://github.com/mossipcams/SaySo/commit/105101ab010ec91eef1b1a8ea138f07d388e1118))
* **satellite:** ship living2 LiveKit with a mel verifier ([ea5e333](https://github.com/mossipcams/SaySo/commit/ea5e3338eec04fcad4dfec4f528a237dbd20fc3c))
* **satellite:** ship scale NanoWakeWord and run it on the Pi ([60fb202](https://github.com/mossipcams/SaySo/commit/60fb202a0559985c936d4277f786cb8dcc8d371b))


### Bug Fixes

* **satellite:** address PR 86 wake review findings ([3e775a4](https://github.com/mossipcams/SaySo/commit/3e775a4489b50f025bea18974dc71a293215ad55))


### Documentation

* **wake:** drop leftover nano names for host data and changelog ([54d024a](https://github.com/mossipcams/SaySo/commit/54d024aaa2e3e921bc238fadb9f41ff22433af85))
* **wake:** record current training-data layout and satellite collection ([292aa1b](https://github.com/mossipcams/SaySo/commit/292aa1b5c5ecc629aa153c043a4e7f9f94f248dc))
* **wake:** record Pi ACAV Nano staging with LiveKit still live ([1851d3f](https://github.com/mossipcams/SaySo/commit/1851d3f2956122fea0c37d7f32d4a371e5d536c3))

## [1.6.1](https://github.com/mossipcams/SaySo/compare/1.6.0...1.6.1) (2026-09-19)


### Bug Fixes

* **deps:** update optional wake-provider dependency ([fd8f69c](https://github.com/mossipcams/SaySo/commit/fd8f69c65affe7b193733eba196d7cdf7f48340e))
* **inference:** parse embedded tool-call arguments for GGUF templates ([98fc6d0](https://github.com/mossipcams/SaySo/commit/98fc6d07763c28da0fc810b798231b16b51d0250))

## [1.6.0](https://github.com/mossipcams/SaySo/compare/1.5.1...1.6.0) (2026-09-18)


### Features

* **satellite:** add opt-in experimental wake provider for SaySo ([5a6a548](https://github.com/mossipcams/SaySo/commit/5a6a5485f56e28cb0e7a6d50963a73b51ce66965))


### Bug Fixes

* **satellite:** disable experimental wake-provider feature-gen workers ([3f2ce69](https://github.com/mossipcams/SaySo/commit/3f2ce69ead13e0652c0575b5b1fec9ab3b92ffd4))
* **satellite:** make experimental wake train config work with 2.1.3 ([27f0f64](https://github.com/mossipcams/SaySo/commit/27f0f6490f5544920dbcb589b3d03aa0daf9d883))
* **satellite:** point experimental wake train yaml at local Piper voice ([df04ca2](https://github.com/mossipcams/SaySo/commit/df04ca2e3dfcfc5fcc4573203be500c82bb12c94))
* **satellite:** set argparse dest for disable-built-in-wake-word ([d70d770](https://github.com/mossipcams/SaySo/commit/d70d7702e9dc69d71d6daf49514034206f843ae9))
* **satellite:** set argparse dest for disable-built-in-wake-word ([948240d](https://github.com/mossipcams/SaySo/commit/948240db349eabf451835adcc689f047bad43235))
* **satellite:** skip experimental wake distillation after train ([a019c50](https://github.com/mossipcams/SaySo/commit/a019c501b99121e34a7f4ef52c26f333280c6b27))

## [1.5.1](https://github.com/mossipcams/SaySo/compare/1.5.0...1.5.1) (2026-09-18)


### Bug Fixes

* **satellite:** regenerate LVA patches so CI can apply them ([b7d19cb](https://github.com/mossipcams/SaySo/commit/b7d19cb218ec9fdc5afcaf6e58d9a6ebf44d2d31))
* **satellite:** send each STT command block once ([72b9b22](https://github.com/mossipcams/SaySo/commit/72b9b223f44d77fb219bee5e0490f8a15673cdae))

## [1.5.0](https://github.com/mossipcams/SaySo/compare/1.4.0...1.5.0) (2026-09-17)


### Features

* **evals:** consolidate evaluation onto one production-contract pipeline ([98ae012](https://github.com/mossipcams/SaySo/commit/98ae012cb2bcb0d280d123969166742413e8830e))


### Bug Fixes

* **evals:** stop runner from importing training jsonschema chain ([d606b71](https://github.com/mossipcams/SaySo/commit/d606b71c4780f30e0bde259c8524352090b2ffe4))

## [1.4.0](https://github.com/mossipcams/SaySo/compare/1.3.1...1.4.0) (2026-09-16)


### Features

* pick the local model from a dropdown in options ([ccbc22e](https://github.com/mossipcams/SaySo/commit/ccbc22eb2fd2fa7a6f620057d83c5c7f1b85a547))


### Bug Fixes

* coerce numeric options to int so the embedded backend loads ([589026f](https://github.com/mossipcams/SaySo/commit/589026ffe5269b636685f3de12f0b9d749f83927))

## [1.3.1](https://github.com/mossipcams/SaySo/compare/1.3.0...1.3.1) (2026-09-16)


### Bug Fixes

* **deps:** update all non-major dependencies ([a2fea61](https://github.com/mossipcams/SaySo/commit/a2fea61b1e70a75d3ddb2434a0b43d92307630b3))
* restore fail-closed parsing of malformed HTTP tool_calls ([2034ea0](https://github.com/mossipcams/SaySo/commit/2034ea01d03e977797962a8a803dc8efd8935dda))

## [1.3.0](https://github.com/mossipcams/SaySo/compare/1.2.0...1.3.0) (2026-09-16)


### Features

* **integration:** run inference on the CPU inside the integration ([95a7730](https://github.com/mossipcams/SaySo/commit/95a77300f38bb65b0fae117bcc13f78ae145f12d))
* **scripts:** verify the native backend and publish model weights ([03ff8df](https://github.com/mossipcams/SaySo/commit/03ff8df242a0e45019558fc97b5fd75d023d3d2e))


### Bug Fixes

* handle satellite routing and action acknowledgements ([8890f79](https://github.com/mossipcams/SaySo/commit/8890f79e4e6b2e083520ec5ed4b469b0d69ff4a7))


### Documentation

* record the shipped model and correct the champion ([d1224f3](https://github.com/mossipcams/SaySo/commit/d1224f3f7fb3cd7ec016c3fcc55dd9822804b27e))

## [1.2.0](https://github.com/mossipcams/SaySo/compare/1.1.0...1.2.0) (2026-09-14)


### Features

* **training:** ground the gauntlet v2 corpus and teach the namespaced tool contract ([d8b18a6](https://github.com/mossipcams/SaySo/commit/d8b18a69668d56258347ac6609be05775c62e499))


### Bug Fixes

* **schema:** compile Home Assistant tool parameters through probatio ([9dc1b3a](https://github.com/mossipcams/SaySo/commit/9dc1b3af5797cf6b28f9991e18f6a36d83feac58))

## [1.1.0](https://github.com/mossipcams/SaySo/compare/1.0.1...1.1.0) (2026-09-13)


### Features

* **training:** ground generation in actual labels and real-home topology ([7e9776f](https://github.com/mossipcams/SaySo/commit/7e9776f5f48569097b9524931df5eaa938f11b3e))
* **training:** stage 40k grounded gauntlet prep on ajax/new-data-generation ([b8203c7](https://github.com/mossipcams/SaySo/commit/b8203c747be58cae355ea0312d549fb10e9f42e3))


### Bug Fixes

* **routing:** prefer control domains over non-control name collisions ([ad7b818](https://github.com/mossipcams/SaySo/commit/ad7b818b27e3420adbdbea49f86cf9dbca8a6d7a))
* **satellite:** correct wake_skip_ms docs and pin it to the measured lag ([3a035cd](https://github.com/mossipcams/SaySo/commit/3a035cdebb6e39bc1b43666089072e3d71f9093f))
* **satellite:** measure the detection lag with the model, not an envelope ([95ef71f](https://github.com/mossipcams/SaySo/commit/95ef71f2e579d21bb994c61d0b6d2527b78effa1))
* **satellite:** native-rate capture, sample-ordered handoff, STT audio capture ([43c4548](https://github.com/mossipcams/SaySo/commit/43c454854d9c6d5870c3b783f390399c688ef07d))
* **satellite:** phase-correct resampling, exact record() contract, unwedgeable wake handoff ([a3709f0](https://github.com/mossipcams/SaySo/commit/a3709f03f02294a8b7d3b4d9961f784892ba7fc6))
* **satellite:** pin mic gain/AGC/NS against HA, widen the anti-alias filter ([8a1ffd6](https://github.com/mossipcams/SaySo/commit/8a1ffd67121c83d0f9e3bbbcc3c88829b32f4c8b))
* **satellite:** raise the wake lookback to the 4th measured lag ([9a0600e](https://github.com/mossipcams/SaySo/commit/9a0600eae55520fe31373ae4cb79cde530b92b8a))
* **satellite:** size the wake lookback from mined clips, not inference ([e14ed4e](https://github.com/mossipcams/SaySo/commit/e14ed4e2745a9d2f7a8f0747a53f6d83859d3124))


### Documentation

* **satellite:** state the VAD-latch evidence correctly ([ded2aff](https://github.com/mossipcams/SaySo/commit/ded2affa078e958b66e3596cce604c33cb21a0fe))
* **training:** record 40k grounded gauntlet v4 launch ([8ef7be3](https://github.com/mossipcams/SaySo/commit/8ef7be3902e95d5c001a76df4fb8f4aff11e79c4))

## [1.0.1](https://github.com/mossipcams/SaySo/compare/1.0.0...1.0.1) (2026-09-11)


### Documentation

* **agents:** always save an md plan before implementing ([9deb72c](https://github.com/mossipcams/SaySo/commit/9deb72c3e8cef2865fcd158f7d7f42caf596cd96))

## [1.0.0](https://github.com/mossipcams/SaySo/compare/0.7.0...1.0.0) (2026-09-10)


### ⚠ BREAKING CHANGES

* **satellite:** the satellite is a system unit now. Existing installs must disable the old user unit, create the service account, and install the unit under /etc/systemd/system:

### Features

* **tracing:** reconstruct every voice interaction end to end ([a0a8b53](https://github.com/mossipcams/SaySo/commit/a0a8b534ee7277f123ba8997dd5495df6ab7870d))


### Bug Fixes

* **satellite:** run as a system service instead of a systemd --user unit ([0a5142b](https://github.com/mossipcams/SaySo/commit/0a5142b0fa96f78f43137fb5e04b47e35da1ebcb))

## [0.7.0](https://github.com/mossipcams/SaySo/compare/0.6.0...0.7.0) (2026-09-10)


### Features

* **training:** derive deterministic linguistics from OHF intents ([5ae3174](https://github.com/mossipcams/SaySo/commit/5ae3174c930cf4bc0fa77d40630b3ae805b5f84f))
* **training:** fetch a real Home Assistant home for generation ([6370869](https://github.com/mossipcams/SaySo/commit/6370869044f05874e0933facec5758731633d3c1))
* **training:** mix a real home into v3 generation behind a rate and a cap ([a8a6c57](https://github.com/mossipcams/SaySo/commit/a8a6c57192ef6896c0c3efdac56d94ab8178c410))


### Bug Fixes

* **satellite:** make wake inference keep up with the hop, and mine hard negatives ([2861fa6](https://github.com/mossipcams/SaySo/commit/2861fa6dae43c1eab35429a6e95bf67f9d83581d))
* **training:** make generated requests grammatical English ([c3a50ae](https://github.com/mossipcams/SaySo/commit/c3a50ae7b2d3686549d8cdf243628ed562aefdff))
* **training:** preserve request semantics and reject contradictory labels ([6fdd46b](https://github.com/mossipcams/SaySo/commit/6fdd46be968ed67f29cf89bcad700e6d9f01b695))
* **training:** require a verb in every rendered scene request ([da8274c](https://github.com/mossipcams/SaySo/commit/da8274c04dbfc89183e84c36501a4f2d94b44b52))


### Documentation

* **satellite:** record the wake-word data strategy and a leaner retrain config ([e4ce8cd](https://github.com/mossipcams/SaySo/commit/e4ce8cdf05b9f35ba2c5751bf4f8362d57568436))
* **training:** record audited semantic corpus and fresh Base run ([39ff8da](https://github.com/mossipcams/SaySo/commit/39ff8daa75328f0c5750e92975ed4abb499c2ef9))
* **training:** record early feedback restart and memory benchmark ([1883de8](https://github.com/mossipcams/SaySo/commit/1883de8361471d144fa7c5c9b8a1425a56138006))

## [0.6.0](https://github.com/mossipcams/SaySo/compare/0.5.3...0.6.0) (2026-09-08)


### Features

* **training:** add an in-repo raw-completion scorer ([40e5207](https://github.com/mossipcams/SaySo/commit/40e5207ac707819f86da56320141ff3442ecc938))
* **training:** add apostrophe-safe parser and corrective curriculum ([9626d1f](https://github.com/mossipcams/SaySo/commit/9626d1ffdcb42072cd2958f11e7abfa9903e0f40))
* **training:** add first Base SFT quality eval and 10k generator ([aa0f367](https://github.com/mossipcams/SaySo/commit/aa0f367e46492415648a4d8ce8a2a876ff958ad4))
* **training:** add v3 quality gold and shadow eval ([0fbdea8](https://github.com/mossipcams/SaySo/commit/0fbdea85d49db85a4f4d002239e5d58e566a2cc6))
* **training:** expand Assist catalog and add device-type tier schema v2 ([d955c30](https://github.com/mossipcams/SaySo/commit/d955c30341c79bd8d158b8eebc81810e15abe7ea))
* **training:** expand synthetic generator with capability registry ([606b3a2](https://github.com/mossipcams/SaySo/commit/606b3a29c1a42c2093fd656e0d6bc4e6f27baefb))
* **training:** pin synthetic generation to schema v2 tool catalog ([55ee03c](https://github.com/mossipcams/SaySo/commit/55ee03c43194dcb0e629b47280f9ce9014a50b53))


### Bug Fixes

* **training:** correct and extend the v3 quality suites ([0984d2c](https://github.com/mossipcams/SaySo/commit/0984d2cef3e4e4f9ea01cb99073a80b0eadeed32))
* **training:** deduplicate entity names in the Home Assistant overview ([7e5e3b2](https://github.com/mossipcams/SaySo/commit/7e5e3b26227167d5dffb80317e73c5fea313fa30))
* **training:** keep training areas disjoint from the eval suites ([2b77e77](https://github.com/mossipcams/SaySo/commit/2b77e779c60ed357a377c183ab37e9e6c8e75735))
* **training:** make the v3 dataset trainable and faithful to Home Assistant ([88f83b5](https://github.com/mossipcams/SaySo/commit/88f83b5613dd3aec32bc8c6eadefca2480855fb9))
* **training:** model scripts as Home Assistant exposes them ([1eb94a9](https://github.com/mossipcams/SaySo/commit/1eb94a9d453bf1b70e3ea0d11248fc1575025e83))
* **training:** name entities the way real Home Assistant users do ([d4c9eee](https://github.com/mossipcams/SaySo/commit/d4c9eee394e99334128e98060a9e0b4b506b47b6))
* **training:** score no-call mismatches and aggregate eval metrics correctly ([d643146](https://github.com/mossipcams/SaySo/commit/d643146cf63396387755b489c51e91985a01db12))
* **training:** stop calling JSON parse schema-valid and skip inference errors ([922d4d0](https://github.com/mossipcams/SaySo/commit/922d4d0bc9f4c3313cbe24d6516eb2deb276348e))
* **training:** validate schema from args and use category rate denominators ([d0838ab](https://github.com/mossipcams/SaySo/commit/d0838abbed084371d4af30a82d7234f25bd49895))
* **training:** vary entity names beyond what a run can memorize ([11d20fc](https://github.com/mossipcams/SaySo/commit/11d20fcca60ed69475f7ea93bffb676233db0394))


### Documentation

* **training:** collapse plans onto Base rsLoRA ([e304d45](https://github.com/mossipcams/SaySo/commit/e304d45641960d1683cbb894cdbc46d2b7553b5e))
* **training:** record Run 009 and its dataset ([8d175f6](https://github.com/mossipcams/SaySo/commit/8d175f68bd4220f271c16f13aaee8fcd2fef30fd))
* **training:** record the base baseline and the memorization diagnosis ([437c26a](https://github.com/mossipcams/SaySo/commit/437c26a7cf55423ba9dced1c3d7d9f1d34c708a4))
* **training:** split instructions, design, and run history ([92a3a61](https://github.com/mossipcams/SaySo/commit/92a3a61be994cba74bc3ea1302935df924979f48))

## [0.5.3](https://github.com/mossipcams/SaySo/compare/0.5.2...0.5.3) (2026-09-03)


### Bug Fixes

* flush wake preroll into STT and record HA tool error class ([401f42c](https://github.com/mossipcams/SaySo/commit/401f42cbe2cb7e2e97027cec898031877487df78))

## [0.5.2](https://github.com/mossipcams/SaySo/compare/0.5.1...0.5.2) (2026-09-03)


### Bug Fixes

* keep live voice ack and Assist tool compile working ([a2e05e5](https://github.com/mossipcams/SaySo/commit/a2e05e5c6fb1efc08d6c86e4a9a3e7cab5467196))


### Documentation

* **training:** align plan with LFM ([6d2137f](https://github.com/mossipcams/SaySo/commit/6d2137f2cb5493ae6dec69e472a862096406a276))

## [0.5.1](https://github.com/mossipcams/SaySo/compare/0.5.0...0.5.1) (2026-09-03)


### Bug Fixes

* **sayso:** declare voluptuous-openapi so the conversation agent can load ([2ad2f68](https://github.com/mossipcams/SaySo/commit/2ad2f68ecccaba9014e1c6cd5148365330c9cd28))

## [0.5.0](https://github.com/mossipcams/SaySo/compare/0.4.0...0.5.0) (2026-09-03)


### Features

* **satellite:** add trained Sayso ONNX wake model ([d10377f](https://github.com/mossipcams/SaySo/commit/d10377f7677985fcc3700aed5037d121655ec948))
* **satellite:** detect wake on LVA processed PCM ([3a05d34](https://github.com/mossipcams/SaySo/commit/3a05d3421039120ab9479f18ae35917505ffa51b))
* **training:** lock v1 tool schema and add label-first generation ([f8fdf82](https://github.com/mossipcams/SaySo/commit/f8fdf82fa0d07ff4341a903ba80ca5ea27f9d130))


### Documentation

* align architecture and agent guidance ([ca594a3](https://github.com/mossipcams/SaySo/commit/ca594a346f7960d16415d6f6850db84454dc5fb4))

## [0.4.0](https://github.com/mossipcams/SaySo/compare/0.3.0...0.4.0) (2026-09-03)


### Features

* **satellite:** add Linux Voice Assistant overlay with wake hop fix ([7aa7e28](https://github.com/mossipcams/SaySo/commit/7aa7e28c1a0dc10cc9577651748a01c1953e87f5))


### Bug Fixes

* accept unprefixed model tool names against HA 2026.9 prefixes ([40fd013](https://github.com/mossipcams/SaySo/commit/40fd01343564cc54bbe8948d657d6586742ae000))
* **satellite:** restore wake and TTS voice path ([46e7e28](https://github.com/mossipcams/SaySo/commit/46e7e28c1fcf85d06772ae67f333054064129f0d))
* treat GetLiveContext misses as completed tool results ([2c1a915](https://github.com/mossipcams/SaySo/commit/2c1a915819921b0020cbed1c30bccfb27f2a0e57))


### Documentation

* rewrite AGENTS.md to match the current conversation-agent topology ([579e6dd](https://github.com/mossipcams/SaySo/commit/579e6ddf0bbf7103637d725a9be262f98ab97456))

## [0.3.0](https://github.com/mossipcams/SaySo/compare/0.2.0...0.3.0) (2026-09-02)


### Bug Fixes

* match Release Please tags to existing 0.x releases ([44f43a1](https://github.com/mossipcams/SaySo/commit/44f43a1a5aa969b85f3eda3b0251bbf25ba8fdf1))

## [0.2.0](https://github.com/mossipcams/SaySo/compare/0.1.3...0.2.0) (2026-09-02)


### Features

* Native Home Assistant conversation-agent rewrite on the ajax/full-rebuild branch
