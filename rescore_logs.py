
from inspect_ai.log import write_eval_log
from inspect_ai.log import EvalLog
from inspect_ai import score

from typing import Callable, List
from tqdm import tqdm

from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log

import dotenv
dotenv.load_dotenv()


def get_eval_logs_list(folder_path: str) -> list[EvalLog]:
    eval_logs: list[EvalLog] = []
    for eval_log in list_eval_logs(folder_path):
        eval_logs.append(read_eval_log(eval_log))
    return eval_logs



def rescore_log_overwrite(log_dir_path: str | EvalLog, scorer_fnc_list: List[Callable], scorer_params_list: List[dict], notes: str = "", overwrite: bool = True):
    """
    Rescore the log with the given scorer.
    
    Args:
        scorer_fnc: Function to create the scorer (not called)
        scorer_params: Parameters to pass to the scorer function. Key is name of param. Value can be the value, or a function to apply to the log to get the value
        log_dir_path: path to either a single log or directory of logs to rescore 

    Note two limitations:
    1. This does not add the new scorer to the log.scorers list.
    2. This does not work with scorers that require sandbok environments

    """


    if isinstance(log_dir_path, str):
        logs = get_eval_logs_list(log_dir_path)
    else:
        logs = [log_dir_path]
    

    if overwrite: 
        action = "overwrite"
    else:
        action = "append"
    
    for log in tqdm(logs):

        scorers = []
        scorer_infos = []
        for scorer_fnc, scorer_params in zip(scorer_fnc_list, scorer_params_list):
            #Get the scorer params & consturct scorer
            for param_name, param_value in scorer_params.items():
                if callable(param_value):
                    scorer_params[param_name] = param_value(log)
                elif isinstance(param_value, dict):
                    for key, value in param_value.items():
                        if callable(value):
                            param_value[key] = value(log)
                

            scorers.append(scorer_fnc(**scorer_params))
            scorer_infos.append({'name': scorer_fnc.__name__, 'options': scorer_params, 'metadata': {'notes': notes}})

    
        #Rescore the log
        old_results = log.results
        log = score(log, scorers=scorers, action=action)

        if action == "append":
            log.results.scores = old_results.scores + log.results.scores
            log.eval.scorers = log.eval.scorers + scorer_infos
        
        write_eval_log(log, log.location)



