import csv


class InvalidSalaryError(Exception):
    pass


def bonus(salary, rate=0.1, *extras, **options):
    total = salary * rate + sum(extras)
    if "cap" in options and total > options["cap"]:
        return options["cap"]
    return total


class Employee:
    def __init__(self, name, salary):
        if salary < 0:
            raise InvalidSalaryError(f"Invalid salary: {salary}")
        self.name = name
        self.salary = salary

    def annual_salary(self):
        return self.salary * 12

    def get_details(self):
        return f"Employee: {self.name}, Salary: {self.salary}, Annual: {self.annual_salary()}"


class Manager(Employee):
    def __init__(self, name, salary, team_size):
        super().__init__(name, salary)
        self.team_size = team_size

    def get_details(self):
        return (
            f"Manager: {self.name}, Salary: {self.salary}, "
            f"Annual: {self.annual_salary()}, Team Size: {self.team_size}"
        )


def main():
    employees = []
    with open("data/employees.csv", mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            row["id"] = int(row["id"])
            row["salary"] = int(row["salary"])
            employees.append(row)

    above_50000 = [emp["name"] for emp in employees if emp["salary"] > 50000]
    print(f"Above 50000: {above_50000}")

    chennai_emps = list(filter(lambda emp: emp["city"] == "Chennai", employees))
    chennai_names = [emp["name"] for emp in chennai_emps]
    print(f"Chennai: {chennai_names}")

    raised_salaries = list(map(lambda emp: emp["salary"] * 1.10, employees))

    for sal in [0, 30000, 45000, 60000, 90000, 52000]:
        if sal == 0:
            continue
        if sal > 85000:
            break

    try:
        emp = Employee("Test", -500)
    except InvalidSalaryError as e:
        print(f"Error: {e}")
    finally:
        print("Transaction finished")


if __name__ == "__main__":
    main()