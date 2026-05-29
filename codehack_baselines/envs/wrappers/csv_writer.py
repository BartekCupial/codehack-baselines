import csv
import os
from pathlib import Path

import gymnasium as gym


class CSVWriter(gym.Wrapper):
    def __init__(self, env, task, csv_filename):
        super().__init__(env)

        self.task = task
        self.csv_filename = csv_filename
        self.episode_idx = 0
        self.csv_file = None
        self.csv_writer = None

    def reset(self, *, seed=None, options=None):
        self.steps = 0

        # close csv writer
        if self.csv_file is not None:
            self.csv_file.close()
            self.episode_idx += 1

        # setup the csv_writer
        Path(self.csv_filename).parent.mkdir(exist_ok=True, parents=True)
        self.csv_file = open(self.csv_filename, mode="a", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file, escapechar="˘", quoting=csv.QUOTE_MINIMAL)
        self.csv_writer.writerow(["Step", "Action", "Reasoning", "Observation", "Reward", "Done"])
        self.csv_file.flush()

        # reset the environment
        obs, info = super().reset(seed=seed, options=options)

        # save first observation
        self.csv_writer.writerow(
            [
                -1,
                "",
                "",
                obs["text"]["short_term_context"] + "\n" + obs["text"]["long_term_context"],
                0.0,
                False,
            ]
        )
        self.csv_file.flush()

        return obs, info

    def step(self, action):
        # step the environment
        obs, reward, term, trun, info = super().step(action)
        done = term or trun

        # save data to csv
        self.csv_writer.writerow(
            [
                self.steps,
                action,
                "",
                obs["text"]["short_term_context"] + "\n" + obs["text"]["long_term_context"],
                reward,
                done,
            ]
        )
        self.csv_file.flush()

        if done:
            os.fsync(self.csv_file.fileno())  # force disk write

        return obs, reward, term, trun, info
