from resume_parser import ResumeParser

def test_calculate_score():
    parser = ResumeParser()

    # Mock sample inputs
    skills = ["python", "django", "aws", "docker", "sql"]
    experience = ["5 years", "2 years", "6 months"]
    jobs = ["Backend Engineer at Google", "DevOps Engineer at Amazon"]

    # Run the score calculation
    score = parser.calculate_score(skills, experience, jobs)
    print(f"Calculated Score: {score}%")

    # Validation
    assert 0 <= score <= 100, "Score is out of expected range (0–100)"

if __name__ == "__main__":
    test_calculate_score()
