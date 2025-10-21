from openai import OpenAI
from typing import List, Dict
import json

class NamingAgent:

    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", 
                 temperature: float = 0.3):
        """
        Args:
            api_key: OpenAI API key
            model: LLM model to use
            temperature: Sampling temperature (lower = more consistent)
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
    
    def batch_name_topics(self, topics_data: List[Dict]) -> Dict[int, str]:
        """
        Generate names for multiple topics in a single API call
        
        Args:
            topics_data: List of dicts with 'cluster_id', 'keywords', 'sample_reviews'
            
        Returns:
            Dict mapping cluster_id -> topic_name
        """
        if not topics_data:
            return {}
        
        print(f"\nGenerating names for {len(topics_data)} topics using {self.model}...")
        
        # Build batch prompt
        prompt = self._build_batch_prompt(topics_data)
        
        try:
            # Single API call for all topics
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=2000
            )
            
            # Parse response
            content = response.choices[0].message.content
            topic_names = self._parse_response(content, topics_data)
            
            # Calculate cost
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            cost = self._estimate_cost(input_tokens, output_tokens)
            
            print(f"Generated {len(topic_names)} topic names")
            print(f"API Cost: ${cost:.4f}")
            print(f"Tokens: {input_tokens} in + {output_tokens} out")
            
            return topic_names
            
        except Exception as e:
            print(f"LLM naming failed: {e}")
            print("Falling back to keyword-based names")
            return self._fallback_naming(topics_data)
    
    def _get_system_prompt(self) -> str:
        """System prompt for topic naming"""
        return """You are an expert at analyzing customer feedback and creating concise, actionable topic labels.

Your task: Generate short, clear topic names (2-5 words) for customer review clusters.

Requirements:
1. Names should be specific and actionable (e.g., "Late Delivery" not "Problems")
2. Focus on the core issue/request/feedback
3. Use business-friendly language
4. Be consistent in naming style
5. Distinguish between similar topics

Examples:
- Keywords: ["delivery", "late", "time", "delayed"] → "Late Delivery"
- Keywords: ["food", "cold", "temperature", "not hot"] → "Food Temperature Issue"
- Keywords: ["rider", "rude", "behavior", "attitude"] → "Delivery Partner Behavior"
- Keywords: ["app", "crash", "not working", "error"] → "App Crash Issue"
"""
    
    def _build_batch_prompt(self, topics_data: List[Dict]) -> str:
        """Build prompt with all topics"""
        prompt = "Generate concise topic names for these customer feedback clusters:\n\n"
        
        for i, topic in enumerate(topics_data, 1):
            cluster_id = topic['cluster_id']
            keywords = topic['keywords']
            samples = topic.get('sample_reviews', [])[:3]  # Max 3 samples
            
            prompt += f"Topic {cluster_id}:\n"
            prompt += f"Keywords: {', '.join(keywords)}\n"
            
            if samples:
                prompt += "Sample reviews:\n"
                for sample in samples:
                    prompt += f"- {sample[:100]}...\n"
            
            prompt += "\n"
        
        prompt += "\nProvide output as JSON array: [{\"cluster_id\": X, \"topic_name\": \"Name\"}]"
        
        return prompt
    
    def _parse_response(self, content: str, topics_data: List[Dict]) -> Dict[int, str]:
        """Parse LLM response into topic names"""
        try:
            # Try to extract JSON
            json_start = content.find('[')
            json_end = content.rfind(']') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = content[json_start:json_end]
                parsed = json.loads(json_str)
                
                return {item['cluster_id']: item['topic_name'] for item in parsed}
            else:
                # Fallback: parse line by line
                return self._parse_line_by_line(content, topics_data)
                
        except Exception as e:
            print(f"JSON parsing failed: {e}")
            return self._fallback_naming(topics_data)
    
    def _parse_line_by_line(self, content: str, topics_data: List[Dict]) -> Dict[int, str]:
        """Parse non-JSON response line by line"""
        topic_names = {}
        lines = content.split('\n')
        
        for line in lines:
            # Look for patterns like "Topic 0: Name" or "0: Name"
            for topic in topics_data:
                cid = topic['cluster_id']
                if f"Topic {cid}:" in line or f"{cid}:" in line:
                    # Extract name after colon
                    name = line.split(':', 1)[-1].strip()
                    # Clean up quotes and extra text
                    name = name.strip('"\'').split('\n')[0].strip()
                    if name:
                        topic_names[cid] = name
        
        return topic_names
    
    def _fallback_naming(self, topics_data: List[Dict]) -> Dict[int, str]:
        """Fallback: Generate names from keywords"""
        topic_names = {}
        
        for topic in topics_data:
            cluster_id = topic['cluster_id']
            keywords = topic['keywords'][:3]  # Use top 3 keywords
            
            # Capitalize and join
            name = ' '.join(word.capitalize() for word in keywords)
            topic_names[cluster_id] = name
        
        return topic_names
    
    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Estimate API cost
        GPT-4o-mini pricing: $0.150 / 1M input tokens, $0.600 / 1M output tokens
        """
        input_cost = (input_tokens / 1_000_000) * 0.15
        output_cost = (output_tokens / 1_000_000) * 0.60
        return input_cost + output_cost