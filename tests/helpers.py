from types import SimpleNamespace


class SmokeTokenizer:
    eos_token_id = 0

    def convert_ids_to_tokens(self, token_ids):
        return [str(token_id) for token_id in token_ids]

    def convert_tokens_to_string(self, tokens):
        return " ".join(tokens)

    def encode(self, text, add_special_tokens=False):
        return [1] if text else []


class SmokeLLMBackend:
    tokenizer = SmokeTokenizer()


def ns(**kwargs):
    return SimpleNamespace(**kwargs)


def make_smoke_config(tmp_path):
    return ns(
        agent=ns(
            type="random",
            max_history=2,
            max_image_history=0,
            max_cot_history=0,
            actor=ns(sampling_params=ns(include_stop_str_in_output=True, max_tokens=1)),
        ),
        generation_config=ns(
            non_eos_penalty=0.0,
            invalid_action_penalty=0.0,
        ),
        train=ns(gamma=1.0),
        exp_manager=ns(output_dir=str(tmp_path)),
        envs=ns(
            env_kwargs=ns(seed=123, record_videos=False),
            instruction_prompt_kwargs={
                "use_wiki_tips": False,
                "use_game_mechanics_tips": False,
            },
            codehack_kwargs=ns(
                character="val-hum-law-fem",
                max_episode_steps=1000,
                no_progress_timeout=150,
                no_strategy_progress_timeout=150,
                penalty_step=0.0,
                penalty_time=0.0,
                fn_penalty_step="constant",
                savedir=None,
                save_ttyrec_every=0,
                state_counter=None,
                autopickup=False,
                pet=True,
                allow_all_yn_questions=True,
                allow_all_modes=True,
                skip_more=True,
                max_strategy_steps=1000,
                save_on_exception=False,
                monitor=False,
                strategies_loc="codehack.bot.strategies",
                panics_loc="codehack.bot.panics",
                strategies=[],
                panics=[],
                primitives=True,
                use_map_description=False,
                use_char_xml_tags=False,
                num_recent_observations=1,
            ),
        ),
    )
