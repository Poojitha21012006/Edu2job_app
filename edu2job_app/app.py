from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_mysqldb import MySQL
import MySQLdb.cursors
import json
import traceback
import os
import sys

# --- ML import area (kept from your code) ---
try:
    import joblib
except Exception as e:
    joblib = None
    print("⚠️ joblib not available. Install with: python -m pip install joblib")
    print("   Import error:", e)

MODEL_PATH = "job_model.pkl"
model = None
if joblib is not None:
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            print("✅ Loaded ML model from", MODEL_PATH)
        except Exception as e:
            print("⚠️ Failed to load model with joblib:", e)
            model = None
    else:
        print(f"ℹ️ Model file not found at {MODEL_PATH} — place your trained model there.")
else:
    print("ℹ️ ML model integration disabled until joblib is installed.")

# ----------------------
# Additional imports needed for history charts / utilities
# ----------------------
from collections import Counter
import matplotlib
# Use Agg backend for headless servers / Flask
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)
app.secret_key = "replace_with_strong_key"  # change before production

# --- MySQL Config ---
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'Poojitha@2006'
app.config['MYSQL_DB'] = 'edu2job'

mysql = MySQL(app)


# ----------------------
# Helpers (unchanged)
# ----------------------
def get_table_columns(table_name):
    """
    Return a set of column names present in the given table.
    """
    cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    try:
        cur.execute(f"SHOW COLUMNS FROM `{table_name}`")
        rows = cur.fetchall()
        cols = set()
        for r in rows:
            if isinstance(r, dict) and 'Field' in r:
                cols.add(r['Field'])
            else:
                cols.add(r[0])
        return cols
    finally:
        cur.close()


def update_table_by_id(table, id_column, id_value, data_map):
    cols_available = get_table_columns(table)
    pairs = [(k, v) for k, v in data_map.items() if k in cols_available]
    if not pairs:
        return False
    cols = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]
    set_clause = ", ".join([f"{c}=%s" for c in cols])
    sql = f"UPDATE `{table}` SET {set_clause} WHERE `{id_column}`=%s"
    vals.append(id_value)
    cur = mysql.connection.cursor()
    try:
        cur.execute(sql, tuple(vals))
        mysql.connection.commit()
        return True
    finally:
        cur.close()


def insert_into_predictions(payload_map):
    table = "predictions"
    cols_available = get_table_columns(table)
    pairs = [(k, v) for k, v in payload_map.items() if k in cols_available]
    if not pairs:
        return False, "No matching prediction columns exist in DB."
    cols = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]
    placeholders = ", ".join(["%s"] * len(cols))
    col_list = ", ".join([f"`{c}`" for c in cols])
    sql = f"INSERT INTO `{table}` ({col_list}) VALUES ({placeholders})"
    cur = mysql.connection.cursor()
    try:
        cur.execute(sql, tuple(vals))
        mysql.connection.commit()
        inserted_id = cur.lastrowid
        return True, inserted_id
    except Exception as e:
        return False, str(e)
    finally:
        cur.close()


# ----------------------
# Prediction logic (unchanged except expanded roles)
# ----------------------
def compute_role_scores(skills_percent, degree, specialization, cgpa, experience):
    roles = [
        "Data Scientist",
        "Software Developer",
        "Frontend Developer",
        "Backend Developer",
        "DevOps Engineer",
        "Embedded Engineer",
        "Civil Engineer",
        "Business Analyst",
        "Product Manager",
        "Machine Learning Engineer",
        "Web Developer",
        "Database Administrator",
        "System Analyst",
        "Network Engineer",
        "Cybersecurity Specialist",
        "Cloud Engineer"
    ]
    scores = {r: 0.0 for r in roles}
    lower_skills = {k.strip().lower(): v for k, v in (skills_percent or {}).items()}

    if 'python' in lower_skills:
        scores["Data Scientist"] += lower_skills['python'] * 2.0
        scores["Machine Learning Engineer"] += lower_skills['python'] * 1.8
        scores["Backend Developer"] += lower_skills['python'] * 0.8

    for ml_skill in ['tensorflow', 'keras', 'pytorch', 'scikit-learn', 'ml']:
        if ml_skill in lower_skills:
            scores["Machine Learning Engineer"] += lower_skills[ml_skill] * 2.0 if ml_skill in lower_skills else 0

    if 'javascript' in lower_skills:
        scores["Frontend Developer"] += lower_skills['javascript'] * 2.0
        scores["Web Developer"] += lower_skills['javascript'] * 1.5
    if 'html' in lower_skills or 'css' in lower_skills:
        scores["Frontend Developer"] += (lower_skills.get('html', 0) + lower_skills.get('css', 0)) * 1.2
        scores["Web Developer"] += (lower_skills.get('html', 0) + lower_skills.get('css', 0)) * 0.8

    if 'sql' in lower_skills or 'oracle' in lower_skills or 'mysql' in lower_skills:
        scores["Database Administrator"] += (lower_skills.get('sql', 0) + lower_skills.get('oracle', 0) + lower_skills.get('mysql', 0)) * 1.8
        scores["Business Analyst"] += lower_skills.get('sql', 0) * 1.0
        scores["Data Scientist"] += lower_skills.get('sql', 0) * 0.8

    for cloud_kw in ['aws','azure','gcp','cloud']:
        if cloud_kw in lower_skills:
            scores["Cloud Engineer"] += lower_skills[cloud_kw] * 2.0
            scores["DevOps Engineer"] += lower_skills[cloud_kw] * 1.2
    if 'linux' in lower_skills or 'docker' in lower_skills or 'kubernetes' in lower_skills:
        scores["DevOps Engineer"] += (lower_skills.get('linux', 0) + lower_skills.get('docker', 0) + lower_skills.get('kubernetes', 0)) * 1.5
        scores["Backend Developer"] += lower_skills.get('linux', 0) * 0.5

    if 'networking' in lower_skills or 'routers' in lower_skills:
        scores["Network Engineer"] += (lower_skills.get('networking', 0) + lower_skills.get('routers', 0)) * 2.0
    if 'security' in lower_skills or 'firewall' in lower_skills or 'encryption' in lower_skills:
        scores["Cybersecurity Specialist"] += (lower_skills.get('security', 0) + lower_skills.get('firewall', 0) + lower_skills.get('encryption', 0)) * 2.0

    if 'c' in lower_skills or 'c++' in lower_skills or 'embedded' in lower_skills:
        scores["Embedded Engineer"] += (lower_skills.get('c', 0) + lower_skills.get('c++', 0) + lower_skills.get('embedded', 0)) * 2.0

    if 'excel' in lower_skills or 'reporting' in lower_skills or 'communication' in lower_skills:
        scores["Business Analyst"] += (lower_skills.get('excel', 0) + lower_skills.get('reporting', 0) + lower_skills.get('communication', 0)) * 1.4

    if 'java' in lower_skills or 'spring' in lower_skills:
        scores["Software Developer"] += lower_skills.get('java', 0) * 1.6
        scores["Backend Developer"] += lower_skills.get('java', 0) * 1.1
    if 'react' in lower_skills or 'angular' in lower_skills or 'vue' in lower_skills:
        scores["Frontend Developer"] += (lower_skills.get('react', 0) + lower_skills.get('angular', 0) + lower_skills.get('vue', 0)) * 1.8
        scores["Web Developer"] += (lower_skills.get('react', 0) + lower_skills.get('angular', 0) + lower_skills.get('vue', 0)) * 1.2

    spec = (specialization or "").lower()
    if "cse" in spec or "computer" in spec or "it" in spec:
        scores["Software Developer"] += 8
        scores["Backend Developer"] += 4
    if "e.c.e" in spec or "electronics" in spec or "eee" in spec:
        scores["Embedded Engineer"] += 6

    try:
        exp_val = float(experience or 0)
    except:
        exp_val = 0.0
    try:
        cgpa_val = float(cgpa or 0)
    except:
        cgpa_val = 0.0

    for r in scores:
        if r in ["Data Scientist", "Machine Learning Engineer", "Embedded Engineer", "Software Developer", "Backend Developer", "Frontend Developer", "DevOps Engineer"]:
            scores[r] += (cgpa_val / 10.0) * 6.0
        scores[r] += min(exp_val, 10) * (1.2 if r in ["Software Developer", "Backend Developer", "DevOps Engineer", "Cloud Engineer", "Network Engineer"] else 0.6)

    total = sum(scores.values())
    if total <= 0:
        return {r: round(100.0 / len(scores), 2) for r in scores}
    return {r: round((scores[r] / total) * 100.0, 2) for r in scores}


# ----------------------
# Routes (unchanged except history + delete endpoint)
# ----------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        first_name = request.form.get('first_name', '').strip()
        last_name = request.form.get('last_name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', '')
        if password != confirm:
            flash("Passwords do not match.", "danger")
            return redirect(url_for('register'))
        cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
        try:
            cur.execute("SELECT id FROM users WHERE email=%s", (email,))
            if cur.fetchone():
                flash("Email already registered.", "danger")
                return redirect(url_for('register'))
            cur.execute(
                "INSERT INTO users (first_name, last_name, email, password) VALUES (%s,%s,%s,%s)",
                (first_name, last_name, email, password)
            )
            mysql.connection.commit()
            flash("Successfully Registered! Please login.", "success")
            return redirect(url_for('login'))
        except Exception as e:
            flash("Registration error: " + str(e), "danger")
            return redirect(url_for('register'))
        finally:
            cur.close()
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
        try:
            cur.execute("SELECT * FROM users WHERE email=%s AND password=%s", (email, password))
            user = cur.fetchone()
            if user:
                session['user_id'] = user['id']
                session['first_name'] = user.get('first_name') or ''
                flash("Successfully Logged In!", "success")
                return redirect(url_for('home'))
            else:
                flash("Invalid credentials.", "danger")
                return redirect(url_for('login'))
        finally:
            cur.close()
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for('index'))


@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    try:
        cur.execute("SELECT * FROM users WHERE id=%s", (session['user_id'],))
        user = cur.fetchone()
    finally:
        cur.close()
    return render_template('dashboard.html', user=user)


@app.route('/save_dashboard', methods=['POST'])
def save_dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    degree = request.form.get('degree')
    if degree == "Other":
        degree = request.form.get('degree_other', degree).strip() or degree
    specialization = request.form.get('specialization')
    if specialization == "Other":
        specialization = request.form.get('spec_other', specialization).strip() or specialization
    graduation_year = request.form.get('graduation_year')
    cgpa = request.form.get('cgpa')
    skills = request.form.get('skills')
    certification = request.form.get('certification')
    exp_frontend = request.form.get('exp_frontend')
    exp_backend = request.form.get('exp_backend')
    experience = request.form.get('experience')
    backlogs = request.form.get('backlogs')
    user_update_map = {
        "degree": degree,
        "specialization": specialization,
        "graduation_year": graduation_year,
        "cgpa": cgpa,
        "skills": skills,
        "certification": certification,
        "exp_frontend": exp_frontend,
        "exp_backend": exp_backend,
        "experience": experience,
        "backlogs": backlogs
    }
    try:
        ok = update_table_by_id('users', 'id', session['user_id'], user_update_map)
        if ok:
            flash("Dashboard details updated!", "success")
        else:
            flash("No matching dashboard columns found to update in DB.", "warning")
    except Exception as e:
        flash("Error saving dashboard: " + str(e), "danger")
    return redirect(url_for('home'))


@app.route('/home')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    try:
        cur.execute("SELECT * FROM users WHERE id=%s", (session['user_id'],))
        user = cur.fetchone()
    finally:
        cur.close()
    return render_template('home.html', user=user)


# predict route (kept same as your version)
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        degree = request.form.get('degree')
        degree_other = request.form.get('degree_other')
        if degree == "Other" and degree_other:
            degree = degree_other

        specialization = request.form.get('specialization')
        spec_other = request.form.get('spec_other')
        if specialization == "Other" and spec_other:
            specialization = spec_other

        graduation_year = request.form.get('graduation_year')
        cgpa = request.form.get('cgpa')
        experience = request.form.get('experience')
        certification = request.form.get('certification')
        backlogs = request.form.get('backlogs')

        if not degree or not specialization or not graduation_year or not cgpa or not backlogs or not experience:
            flash("⚠️ Please fill in all required fields before proceeding.", "danger")
            return redirect(url_for('predict'))

        skills_json = request.form.get('skills_data', '')
        skills_percent = {}
        try:
            skills_arr = json.loads(skills_json)
            for it in skills_arr:
                skills_percent[it['skill']] = float(it['pct'])
        except:
            pass

        # Role prediction (rule-based fallback)
        role_scores = compute_role_scores(skills_percent, degree, specialization, cgpa, experience)
        predicted_role = max(role_scores, key=role_scores.get)

        sorted_roles = sorted(role_scores.items(), key=lambda x: x[1], reverse=True)
        top_roles = sorted_roles[:3]

        # Save to DB
        cur = mysql.connection.cursor()
        cur.execute("""
            INSERT INTO predictions (user_id, degree, specialization, graduation_year, cgpa, backlogs, experience, certification,
                                     skills_text, predicted_role, role_scores_json)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (session['user_id'], degree, specialization, graduation_year, cgpa, backlogs, experience, certification,
              json.dumps(skills_percent), predicted_role, json.dumps(role_scores)))
        mysql.connection.commit()
        cur.close()

        # Charts directory
        charts_dir = os.path.join("static", "charts")
        os.makedirs(charts_dir, exist_ok=True)

        # Save pie chart
        pie_filename = None
        if skills_percent:
            plt.figure(figsize=(5, 5))
            plt.pie(list(skills_percent.values()), labels=list(skills_percent.keys()), autopct='%1.1f%%')
            plt.title("Skills Distribution")
            pie_filename = f"charts/skills_{session['user_id']}.png"
            plt.savefig(os.path.join("static", pie_filename))
            plt.close()

        # Save bar chart
        bar_filename = None
        role_labels = list(role_scores.keys())
        role_probs = list(role_scores.values())
        plt.figure(figsize=(9, 5))
        plt.bar(role_labels, role_probs, color="skyblue")
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Probability (%)")
        plt.title("Role Prediction Probabilities")
        bar_filename = f"charts/roles_{session['user_id']}.png"
        plt.tight_layout()
        plt.savefig(os.path.join("static", bar_filename))
        plt.close()

        # Return predict page with chart URLs
        return render_template(
            "predict.html",
            user={"degree": degree, "specialization": specialization, "graduation_year": graduation_year,
                  "cgpa": cgpa, "backlogs": backlogs, "experience": experience, "certification": certification},
            predicted_role=predicted_role,
            top_roles=top_roles,
            pie_chart=pie_filename,
            bar_chart=bar_filename,
            role_labels=role_labels,
            role_probs=role_probs,
            role_scores=role_scores
        )

    cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    cur.execute("SELECT * FROM users WHERE id=%s", (session['user_id'],))
    user = cur.fetchone()
    cur.close()
    return render_template('predict.html', user=user)
#Profile
@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    if request.method == 'POST':
        first_name = request.form.get('first_name')
        last_name = request.form.get('last_name')
        email = request.form.get('email')
        degree = request.form.get('degree')
        if degree == "Other":
            degree = request.form.get('degree_other', degree).strip() or degree
        specialization = request.form.get('specialization')
        if specialization == "Other":
            specialization = request.form.get('spec_other', specialization).strip() or specialization
        graduation_year = request.form.get('graduation_year')
        cgpa = request.form.get('cgpa')
        backlogs = request.form.get('backlogs')
        experience = request.form.get('experience')
        certification = request.form.get('certification')
        user_map = {
            "first_name": first_name,
            "last_name": last_name,
            "email": email,
            "degree": degree,
            "specialization": specialization,
            "graduation_year": graduation_year,
            "cgpa": cgpa,
            "backlogs": backlogs,
            "experience": experience,
            "certification": certification
        }
        try:
            ok = update_table_by_id('users', 'id', session['user_id'], user_map)
            if ok:
                flash("Profile saved successfully ✅", "success")
            else:
                flash("No matching profile columns found in DB to update.", "warning")
        except Exception as e:
            flash("Error saving profile: " + str(e), "danger")

    cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    try:
        cur.execute("SELECT * FROM users WHERE id=%s", (session['user_id'],))
        user = cur.fetchone()
    finally:
        cur.close()
    return render_template("profile.html", user=user)


# ----------------------
# HISTORY (updated) + DELETE endpoint
# ----------------------

@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    cur = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    cur.execute("SELECT * FROM predictions WHERE user_id=%s ORDER BY created_at DESC", (session['user_id'],))
    rows = cur.fetchall()
    cur.close()

    # parse stored JSON and build aggregated counters
    agg_skills = Counter()
    agg_roles = Counter()
    count_rows_with_roles = 0

    for row in rows:
        # parse skills_text (stored JSON string)
        try:
            skills = json.loads(row.get('skills_text') or "{}")
        except:
            skills = {}
        row['skills'] = skills

        for k, v in skills.items():
            try:
                agg_skills[k] += float(v)
            except:
                pass

        # parse role_scores_json (stored JSON string)
        try:
            role_scores = json.loads(row.get('role_scores_json') or "{}")
        except:
            role_scores = {}
        row['role_scores'] = role_scores

        if role_scores:
            count_rows_with_roles += 1
            for k, v in role_scores.items():
                try:
                    agg_roles[k] += float(v)
                except:
                    pass

    # If we have multiple rows, average role probabilities across rows (so bar chart is comparable)
    averaged_roles = {}
    if count_rows_with_roles > 0:
        for k, v in agg_roles.items():
            averaged_roles[k] = round(v / count_rows_with_roles, 2)

    # --- Generate aggregate charts in-memory and encode to base64 to embed in template ---
    pie_url = None
    bar_url = None

    if agg_skills:
        # Sort and group top 6 skills + "Others"
        sorted_skills = agg_skills.most_common()
        top_skills = sorted_skills[:6]
        other_total = sum(v for _, v in sorted_skills[6:])

        labels = [skill for skill, _ in top_skills]
        sizes = [float(v) for _, v in top_skills]

        if other_total > 0:
            labels.append("Others")
            sizes.append(float(other_total))

        # Generate pie chart with legend
        fig, ax = plt.subplots(figsize=(5, 5))
        wedges, texts = ax.pie(sizes, startangle=90)
        ax.legend(wedges, labels, title="Skills", loc="center left", bbox_to_anchor=(1, 0.5))
        ax.set_title("Aggregate Skills Distribution (history)")

        buf = io.BytesIO()
        plt.tight_layout()
        fig.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        pie_url = base64.b64encode(buf.getvalue()).decode('utf-8')

    if averaged_roles:
        labels = list(averaged_roles.keys())
        probs = [float(v) for v in averaged_roles.values()]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(labels, probs)
        ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel("Avg Probability (%)")
        ax.set_title("Average Role Probabilities (history)")
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        bar_url = base64.b64encode(buf.getvalue()).decode('utf-8')

    return render_template('history.html', history=rows, pie_url=pie_url, bar_url=bar_url)

@app.route('/delete_history/<int:pred_id>', methods=['POST'])
def delete_history(pred_id):
    """
    AJAX endpoint to delete a prediction row by id.
    Verifies the record belongs to the current user.
    """
    if 'user_id' not in session:
        return jsonify(success=False, message="Not logged in"), 403

    cur = mysql.connection.cursor()
    try:
        cur.execute("SELECT id FROM predictions WHERE id=%s AND user_id=%s", (pred_id, session['user_id']))
        found = cur.fetchone()
        if not found:
            return jsonify(success=False, message="Record not found or access denied")
        cur.execute("DELETE FROM predictions WHERE id=%s", (pred_id,))
        mysql.connection.commit()
        return jsonify(success=True)
    except Exception as e:
        return jsonify(success=False, message=str(e))
    finally:
        cur.close()

if __name__ == "__main__":
    app.run(debug=True)