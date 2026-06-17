# locustfile.py

from locust import HttpUser, task, between

class RecommendationUser(HttpUser):

    wait_time = between(1, 3)

    @task
    def recommend(self):

        self.client.get(
            "/recommend/00211fdd9b0c202c157eba0bcc7e05c175211ddbfa22533c4ff4cfb7b66a1867"
        )