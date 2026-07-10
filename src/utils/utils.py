import logging

def setup_logger(name: str, log_file: str, level = logging.INFO):
    """
    Set up a custom logger

    Args:
        name (str): logger name
        log_file (str): path to the log file
        level (int): logging level (default: logging.INFO)
    """

    logger = logging.getLogger(name)
    logger.setLevel(level)
    handler = logging.FileHandler(log_file)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger
    