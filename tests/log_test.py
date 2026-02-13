import unittest
import logging
import os
import tempfile
from unittest.mock import MagicMock, patch
from benchmark_suite.utils.logging import BenchmarkLogger

class TestBenchmarkLogger(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.test_name = "test_logger"
        self.logger = BenchmarkLogger(name=self.test_name)
        
        # Create a temporary directory for log files
        self.temp_dir = tempfile.mkdtemp()
        self.log_file = os.path.join(self.temp_dir, "test.log")

    def tearDown(self):
        """Clean up after each test method."""
        # Remove handlers to avoid interference between tests
        if self.logger.logger.handlers:
            for handler in self.logger.logger.handlers[:]:
                self.logger.logger.removeHandler(handler)
        
        # Clean up temporary files
        if os.path.exists(self.log_file):
            os.remove(self.log_file)
        if os.path.exists(self.temp_dir):
            os.rmdir(self.temp_dir)

    def test_logger_initialization(self):
        """Test basic logger initialization."""
        logger = BenchmarkLogger(name=self.test_name)
        self.assertEqual(logger.logger.name, self.test_name)
        self.assertEqual(logger.logger.level, logging.INFO)
        self.assertFalse(logger.wandb_enabled)
        self.assertIsNone(logger._wandb_run)

    def test_logger_with_file(self):
        """Test logger initialization with file output."""
        logger = BenchmarkLogger(name=self.test_name, log_file=self.log_file)
        test_message = "Test log message"
        logger.info(test_message)

        # Verify message was written to file
        with open(self.log_file, 'r') as f:
            log_content = f.read()
            self.assertIn(test_message, log_content)

    def test_logging_levels(self):
        """Test different logging levels."""
        test_message = "Test message"
        with self.assertLogs(self.logger.logger, level='INFO') as log:
            self.logger.debug(test_message)  # Should not be logged at INFO level
            self.logger.info(test_message)
            self.logger.warning(test_message)
            self.logger.error(test_message)
            self.logger.critical(test_message)
            
            # Should have 4 log messages (excluding debug)
            self.assertEqual(len(log.records), 4)
            self.assertIn(test_message, log.output[0])

    @patch('wandb.init')
    def test_wandb_initialization(self, mock_wandb_init):
        """Test W&B initialization."""
        # Mock wandb.init return value
        mock_run = MagicMock()
        mock_run.name = "test_run"
        mock_wandb_init.return_value = mock_run

        # Mock environment variable
        with patch.dict(os.environ, {'WANDB_API_KEY': 'test_key'}):
            config = {
                "wandb": {
                    "enabled": True
                }
            }
            run = self.logger.init_wandb(config, project_name="test_project")
            
            # Verify wandb.init was called correctly
            mock_wandb_init.assert_called_once()
            self.assertTrue(self.logger.wandb_enabled)
            self.assertIsNotNone(run)

    @patch('wandb.init')
    def test_wandb_disabled(self, mock_wandb_init):
        """Test W&B when disabled in config."""
        config = {
            "wandb": {
                "enabled": False
            }
        }
        run = self.logger.init_wandb(config)
        
        # Verify wandb.init was not called
        mock_wandb_init.assert_not_called()
        self.assertFalse(self.logger.wandb_enabled)
        self.assertIsNone(run)

    @patch('wandb.init')
    def test_wandb_missing_api_key(self, mock_wandb_init):
        """Test W&B initialization with missing API key."""
        config = {
            "wandb": {
                "enabled": True
            }
        }
        # Ensure WANDB_API_KEY is not in environment
        with patch.dict(os.environ, {}, clear=True):
            run = self.logger.init_wandb(config)
            
            # Verify wandb.init was not called
            mock_wandb_init.assert_not_called()
            self.assertFalse(self.logger.wandb_enabled)
            self.assertIsNone(run)

    def test_log_model_response(self):
        """Test logging model responses."""
        with patch.object(self.logger, 'log_to_wandb') as mock_log:
            self.logger.wandb_enabled = True
            self.logger._wandb_run = MagicMock()
            
            test_data = {
                "task_name": "test_task",
                "model_name": "test_model",
                "prompt": "test prompt",
                "response": "test response",
                "ground_truth": "test ground truth",
                "metadata": {"key": "value"}
            }
            
            self.logger.log_model_response(**test_data)
            
            # Verify log_to_wandb was called with correct data
            mock_log.assert_called_once()
            call_args = mock_log.call_args[0][0]
            self.assertIn("model_responses/test_task/test_model", call_args)

    def test_log_summary_metrics(self):
        """Test logging summary metrics."""
        with patch.object(self.logger, 'log_to_wandb') as mock_log:
            self.logger.wandb_enabled = True
            self.logger._wandb_run = MagicMock()
            
            metrics = {
                "accuracy": 0.85,
                "f1_score": 0.76
            }
            
            self.logger.log_summary_metrics("test_task", "test_model", metrics)
            
            # Verify log_to_wandb was called with correct metrics
            mock_log.assert_called_once()
            call_args = mock_log.call_args[0][0]
            self.assertIn("summary_metrics/test_task/test_model/accuracy", call_args)
            self.assertIn("summary_metrics/test_task/test_model/f1_score", call_args)

    @patch('wandb.init')
    def test_end_wandb_run(self, mock_wandb_init):
        """Test ending W&B run."""
        # Mock wandb.init return value
        mock_run = MagicMock()
        mock_wandb_init.return_value = mock_run
        
        # Initialize wandb
        with patch.dict(os.environ, {'WANDB_API_KEY': 'test_key'}):
            config = {"wandb": {"enabled": True}}
            self.logger.init_wandb(config)
            
            # End the run
            self.logger.end_wandb_run()
            
            # Verify run.finish was called
            mock_run.finish.assert_called_once()
            self.assertFalse(self.logger.wandb_enabled)
            self.assertIsNone(self.logger._wandb_run)

if __name__ == '__main__':
    unittest.main()